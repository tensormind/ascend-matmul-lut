// Minimal pybind11/torch extension for the static JSON tiling LUT runtime.
//
// It keeps the verified (M, K, N) -> TCubeTiling table in a C++ hash map, and on
// a hit launches the bundled AscendC probe kernel directly through the ACL
// runtime API on the current torch_npu stream. Unsupported shapes/dtypes/layouts
// and all miss cases delegate to at::matmul (lossless torch.matmul fallback).

#include <torch/extension.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>

#include <acl/acl.h>

// Exported by libtorch_npu; avoids pulling torch_npu C++ headers (which bundle
// an older ACL header set) into this extension.
extern "C" int aoti_torch_get_current_npu_stream(int32_t device_index, void** ret_stream);

namespace c10_npu {
// Flushes the torch_npu async task queue and synchronizes the device.
bool npuSynchronizeDevice(bool check_error);
}  // namespace c10_npu

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int kTilingFields = 50;
constexpr int kFieldIndexN = 2;       // FIELDS[2] == "N"
constexpr int kFieldIndexUsed = 0;    // FIELDS[0] == "usedCoreNum"
constexpr int kMaxBChunkCache = 8;
constexpr uint64_t kKeyMaxDim = (1ULL << 20);

struct Entry {
    int64_t M = 0;
    int64_t K = 0;
    int64_t N = 0;
    std::array<int32_t, kTilingFields> tiling{};
    std::vector<std::pair<int64_t, int64_t>> chunks;
};

struct Plan {
    std::vector<std::pair<int64_t, int64_t>> chunks;
    std::vector<at::Tensor> tiling_dev;
    std::vector<uint32_t> used_cores;
};

struct BChunkCache {
    const void* impl = nullptr;
    const void* data_ptr = nullptr;
    int64_t K = 0;
    int64_t N = 0;
    uint64_t version = 0;
    std::vector<at::Tensor> chunks;
};

struct MatmulArgs {
    void* a;
    void* b;
    void* c;
    void* tiling;
};

struct Stats {
    uint64_t calls = 0;
    uint64_t table_hits = 0;
    uint64_t dispatched = 0;
    uint64_t misses = 0;
    uint64_t fallbacks = 0;
    uint64_t launch_errors = 0;
};

class Engine {
public:
    void configure(const std::string& kernel_path, py::list entries) {
        table_.clear();
        plans_.clear();
        bcache_.clear();
        stats_ = Stats{};
        kernel_path_ = kernel_path;
        load_attempted_ = false;
        load_error_.clear();
        // Keep an already loaded function only if the path is unchanged.
        if (loaded_path_ != kernel_path) {
            fn_ = nullptr;
            bin_ = nullptr;
            loaded_path_.clear();
        }

        for (auto item : entries) {
            py::tuple tup = item.cast<py::tuple>();
            TORCH_CHECK(tup.size() == 6, "table entry must have 6 fields");
            uint64_t key = tup[0].cast<uint64_t>();
            Entry e;
            e.M = tup[1].cast<int64_t>();
            e.K = tup[2].cast<int64_t>();
            e.N = tup[3].cast<int64_t>();
            std::vector<int32_t> tiling = tup[4].cast<std::vector<int32_t>>();
            TORCH_CHECK(tiling.size() == kTilingFields, "tiling must have 50 fields");
            std::copy(tiling.begin(), tiling.end(), e.tiling.begin());
            std::vector<std::pair<int64_t, int64_t>> chunks =
                tup[5].cast<std::vector<std::pair<int64_t, int64_t>>>();
            TORCH_CHECK(!chunks.empty(), "chunk plan must not be empty");
            e.chunks = std::move(chunks);
            table_[key] = std::move(e);
        }
    }

    void clear_cache() {
        plans_.clear();
        bcache_.clear();
    }

    void reset() {
        table_.clear();
        plans_.clear();
        bcache_.clear();
        stats_ = Stats{};
    }

    py::dict stats() const {
        py::dict d;
        d["table_size"] = static_cast<uint64_t>(table_.size());
        d["calls"] = stats_.calls;
        d["table_hits"] = stats_.table_hits;
        d["dispatched"] = stats_.dispatched;
        d["misses"] = stats_.misses;
        d["fallbacks"] = stats_.fallbacks;
        d["launch_errors"] = stats_.launch_errors;
        d["kernel_loaded"] = fn_ != nullptr;
        d["kernel_error"] = load_error_;
        return d;
    }

    at::Tensor matmul(const at::Tensor& a, const at::Tensor& b) {
        ++stats_.calls;
        if (a.dim() != 2 || b.dim() != 2) {
            ++stats_.misses;
            return at::matmul(a, b);
        }
        const int64_t M = a.size(0);
        const int64_t K = a.size(1);
        const int64_t Kb = b.size(0);
        const int64_t N = b.size(1);
        if (K != Kb) {
            ++stats_.misses;
            return at::matmul(a, b);
        }
        if (M <= 0 || K <= 0 || N <= 0 ||
            static_cast<uint64_t>(M) >= kKeyMaxDim ||
            static_cast<uint64_t>(K) >= kKeyMaxDim ||
            static_cast<uint64_t>(N) >= kKeyMaxDim) {
            ++stats_.misses;
            return at::matmul(a, b);
        }
        const uint64_t key =
            (static_cast<uint64_t>(M) << 40) |
            (static_cast<uint64_t>(K) << 20) |
            static_cast<uint64_t>(N);
        auto it = table_.find(key);
        if (it == table_.end()) {
            ++stats_.misses;
            return at::matmul(a, b);
        }
        ++stats_.table_hits;

        const Entry& e = it->second;
        if (a.scalar_type() != at::kBFloat16 || b.scalar_type() != at::kBFloat16 ||
            !a.is_contiguous() || !b.is_contiguous() ||
            a.device().type() != c10::DeviceType::PrivateUse1 ||
            a.device() != b.device() ||
            (at::GradMode::is_enabled() && (a.requires_grad() || b.requires_grad()))) {
            ++stats_.fallbacks;
            return at::matmul(a, b);
        }

        c10::DeviceGuard guard(a.device());
        if (!ensure_kernel()) {
            ++stats_.fallbacks;
            return at::matmul(a, b);
        }

        void* raw_stream = nullptr;
        if (aoti_torch_get_current_npu_stream(static_cast<int32_t>(a.device().index()),
                                               &raw_stream) != 0 ||
            raw_stream == nullptr) {
            ++stats_.fallbacks;
            return at::matmul(a, b);
        }
        const aclrtStream stream = static_cast<aclrtStream>(raw_stream);
        Plan& plan = get_plan(key, e, a);
        const int64_t n_chunks = static_cast<int64_t>(plan.chunks.size());

        if (n_chunks == 1) {
            at::Tensor c = at::empty({M, N}, a.options());
            const aclError rc = launch(plan.tiling_dev[0], plan.used_cores[0], stream,
                                       a.data_ptr(), b.data_ptr(), c.data_ptr());
            if (rc != 0) {
                ++stats_.launch_errors;
                return at::matmul(a, b);
            }
            ++stats_.dispatched;
            return c;
        }

        std::vector<at::Tensor> bchunks = get_bchunks(b, e, a);
        std::vector<at::Tensor> cchunks;
        cchunks.reserve(plan.chunks.size());
        for (size_t i = 0; i < plan.chunks.size(); ++i) {
            const auto& cs = plan.chunks[i].first;
            const auto& ce = plan.chunks[i].second;
            at::Tensor cc = at::empty({M, ce - cs}, a.options());
            const aclError rc = launch(plan.tiling_dev[i], plan.used_cores[i], stream,
                                       a.data_ptr(), bchunks[i].data_ptr(), cc.data_ptr());
            if (rc != 0) {
                ++stats_.launch_errors;
                return at::matmul(a, b);
            }
            cchunks.push_back(std::move(cc));
        }
        ++stats_.dispatched;
        return at::cat(cchunks, 1);
    }

private:
    bool ensure_kernel() {
        if (fn_ != nullptr) {
            return true;
        }
        if (load_attempted_) {
            return false;
        }
        load_attempted_ = true;
        if (kernel_path_.empty()) {
            load_error_ = "kernel path is empty";
            return false;
        }
        aclrtBinHandle bin = nullptr;
        aclError rc = aclrtBinaryLoadFromFile(kernel_path_.c_str(), nullptr, &bin);
        if (rc != 0) {
            load_error_ = "aclrtBinaryLoadFromFile failed: " + std::to_string(static_cast<int>(rc));
            return false;
        }
        aclrtFuncHandle fn = nullptr;
        rc = aclrtBinaryGetFunction(bin, "matmul_probe_kernel", &fn);
        if (rc != 0) {
            load_error_ = "aclrtBinaryGetFunction failed: " + std::to_string(static_cast<int>(rc));
            return false;
        }
        bin_ = bin;
        fn_ = fn;
        loaded_path_ = kernel_path_;
        return true;
    }

    Plan& get_plan(uint64_t key, const Entry& e, const at::Tensor& a) {
        auto it = plans_.find(key);
        if (it != plans_.end()) {
            return it->second;
        }
        for (const auto& ch : e.chunks) {
            TORCH_CHECK(ch.first >= 0 && ch.second > ch.first && ch.second <= e.N,
                        "invalid chunk plan");
        }
        Plan plan;
        plan.chunks = e.chunks;
        std::vector<at::Tensor> hosts;
        hosts.reserve(e.chunks.size());
        plan.tiling_dev.reserve(e.chunks.size());
        plan.used_cores.reserve(e.chunks.size());
        const auto cpu_int = at::TensorOptions().dtype(at::kInt).device(at::kCPU);
        const auto dev_int = at::TensorOptions().dtype(at::kInt).device(a.device());
        for (const auto& ch : e.chunks) {
            std::array<int32_t, kTilingFields> vec = e.tiling;
            vec[kFieldIndexN] = static_cast<int32_t>(ch.second - ch.first);
            at::Tensor host = at::empty({kTilingFields}, cpu_int);
            std::memcpy(host.data_ptr(), vec.data(), kTilingFields * sizeof(int32_t));
            at::Tensor dev = at::empty({kTilingFields}, dev_int);
            dev.copy_(host, /*non_blocking=*/false);
            hosts.push_back(std::move(host));
            plan.tiling_dev.push_back(std::move(dev));
            plan.used_cores.push_back(static_cast<uint32_t>(vec[kFieldIndexUsed]));
        }
        // Ensure the asynchronous H2D tiling copies (and torch_npu task queue)
        // are visible to the raw ACL kernel launch before the first use.
        if (!c10_npu::npuSynchronizeDevice(true)) {
            TORCH_CHECK(false, "npuSynchronizeDevice failed while preparing tiling");
        }
        hosts.clear();
        auto res = plans_.emplace(key, std::move(plan));
        return res.first->second;
    }

    std::vector<at::Tensor> get_bchunks(const at::Tensor& b, const Entry& e,
                                       const at::Tensor& a) {
        const void* impl = static_cast<const void*>(b.unsafeGetTensorImpl());
        const void* ptr = b.data_ptr();
        const uint64_t version =
            static_cast<uint64_t>(b.unsafeGetTensorImpl()->version_counter().current_version());
        for (auto it = bcache_.begin(); it != bcache_.end(); ++it) {
            if (it->impl == impl && it->data_ptr == ptr && it->K == e.K &&
                it->N == e.N && it->version == version) {
                return it->chunks;
            }
        }
        std::vector<at::Tensor> chunks;
        chunks.reserve(e.chunks.size());
        for (const auto& ch : e.chunks) {
            chunks.push_back(b.narrow(1, ch.first, ch.second - ch.first).contiguous());
        }
        // One-time weight packing must complete before the first kernel launch.
        if (!c10_npu::npuSynchronizeDevice(true)) {
            TORCH_CHECK(false, "npuSynchronizeDevice failed while preparing B chunks");
        }
        if (bcache_.size() >= kMaxBChunkCache) {
            bcache_.erase(bcache_.begin());
        }
        BChunkCache rec;
        rec.impl = impl;
        rec.data_ptr = ptr;
        rec.K = e.K;
        rec.N = e.N;
        rec.version = version;
        rec.chunks = chunks;
        bcache_.push_back(std::move(rec));
        return chunks;
    }

    aclError launch(const at::Tensor& tiling, uint32_t block_dim, aclrtStream stream,
                    void* a, void* b, void* c) {
        aclrtArgsHandle args_handle = nullptr;
        aclError rc = aclrtKernelArgsInit(static_cast<aclrtFuncHandle>(fn_), &args_handle);
        if (rc != 0) {
            return rc;
        }
        aclrtParamHandle param_handle = nullptr;
        MatmulArgs args{a, b, c, tiling.data_ptr()};
        rc = aclrtKernelArgsAppend(args_handle, &args, sizeof(args), &param_handle);
        if (rc != 0) {
            return rc;
        }
        rc = aclrtKernelArgsFinalize(args_handle);
        if (rc != 0) {
            return rc;
        }
        return aclrtLaunchKernelWithConfig(
            static_cast<aclrtFuncHandle>(fn_), block_dim, stream, nullptr, args_handle, nullptr);
    }

    std::unordered_map<uint64_t, Entry> table_;
    std::unordered_map<uint64_t, Plan> plans_;
    std::vector<BChunkCache> bcache_;
    Stats stats_;

    std::string kernel_path_;
    std::string loaded_path_;
    aclrtBinHandle bin_ = nullptr;
    aclrtFuncHandle fn_ = nullptr;
    bool load_attempted_ = false;
    std::string load_error_;
};

Engine& engine() {
    static Engine e;
    return e;
}

torch::Tensor lut_matmul(const torch::Tensor& input, const torch::Tensor& other,
                         c10::optional<torch::Tensor> out) {
    if (out.has_value()) {
        return at::matmul_out(*out, input, other);
    }
    return engine().matmul(input, other);
}

PyObject* matmul_core(PyObject* input_obj, PyObject* other_obj, PyObject* out_obj) {
    HANDLE_TH_ERRORS
    if (!THPVariable_Check(input_obj) || !THPVariable_Check(other_obj)) {
        PyErr_SetString(PyExc_TypeError, "matmul(): expected Tensor arguments");
        return nullptr;
    }
    const at::Tensor& a = THPVariable_Unpack(input_obj);
    const at::Tensor& b = THPVariable_Unpack(other_obj);
    at::Tensor res;
    if (out_obj != nullptr && out_obj != Py_None) {
        if (!THPVariable_Check(out_obj)) {
            PyErr_SetString(PyExc_TypeError, "matmul(): expected a Tensor for out");
            return nullptr;
        }
        at::Tensor out_t = THPVariable_Unpack(out_obj);
        res = at::matmul_out(out_t, a, b);
    } else {
        res = engine().matmul(a, b);
    }
    return THPVariable_Wrap(res);
    END_HANDLE_TH_ERRORS
}

PyObject* py_matmul_module(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs,
                           PyObject* kwnames) {
    if (kwnames == nullptr && nargs == 2) {
        return matmul_core(args[0], args[1], nullptr);
    }
    PyObject* input = nullptr;
    PyObject* other = nullptr;
    PyObject* out = nullptr;
    if (nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "matmul() takes at most 3 arguments");
        return nullptr;
    }
    if (nargs >= 1) input = args[0];
    if (nargs >= 2) other = args[1];
    if (nargs >= 3) out = args[2];
    if (kwnames != nullptr) {
        const Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* key = PyTuple_GET_ITEM(kwnames, i);
            PyObject* val = args[nargs + i];
            if (PyUnicode_CompareWithASCIIString(key, "input") == 0) {
                if (input != nullptr) {
                    PyErr_SetString(PyExc_TypeError, "matmul(): got multiple values for input");
                    return nullptr;
                }
                input = val;
            } else if (PyUnicode_CompareWithASCIIString(key, "other") == 0) {
                if (other != nullptr) {
                    PyErr_SetString(PyExc_TypeError, "matmul(): got multiple values for other");
                    return nullptr;
                }
                other = val;
            } else if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
                if (out != nullptr) {
                    PyErr_SetString(PyExc_TypeError, "matmul(): got multiple values for out");
                    return nullptr;
                }
                out = val;
            } else {
                PyErr_Format(PyExc_TypeError, "matmul(): unexpected keyword argument '%U'", key);
                return nullptr;
            }
        }
    }
    if (input == nullptr || other == nullptr) {
        PyErr_SetString(PyExc_TypeError, "matmul(): missing required arguments input/other");
        return nullptr;
    }
    return matmul_core(input, other, out);
}

// Bound Tensor.matmul / Tensor.__matmul__ entry: self arrives as the first
// parameter, positional args contain (other[, out]).
PyObject* py_matmul_method(PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                           PyObject* kwnames) {
    if (kwnames == nullptr && nargs == 1) {
        return matmul_core(self, args[0], nullptr);
    }
    PyObject* other = nullptr;
    PyObject* out = nullptr;
    if (nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "matmul() takes at most 2 arguments");
        return nullptr;
    }
    if (nargs >= 1) other = args[0];
    if (nargs >= 2) out = args[1];
    if (kwnames != nullptr) {
        const Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        for (Py_ssize_t i = 0; i < nkw; ++i) {
            PyObject* key = PyTuple_GET_ITEM(kwnames, i);
            PyObject* val = args[nargs + i];
            if (PyUnicode_CompareWithASCIIString(key, "other") == 0) {
                if (other != nullptr) {
                    PyErr_SetString(PyExc_TypeError, "matmul(): got multiple values for other");
                    return nullptr;
                }
                other = val;
            } else if (PyUnicode_CompareWithASCIIString(key, "out") == 0) {
                if (out != nullptr) {
                    PyErr_SetString(PyExc_TypeError, "matmul(): got multiple values for out");
                    return nullptr;
                }
                out = val;
            } else {
                PyErr_Format(PyExc_TypeError, "matmul(): unexpected keyword argument '%U'", key);
                return nullptr;
            }
        }
    }
    if (other == nullptr) {
        PyErr_SetString(PyExc_TypeError, "matmul(): missing required argument other");
        return nullptr;
    }
    return matmul_core(self, other, out);
}

PyMethodDef g_module_matmul_def = {
    "matmul",
    reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(py_matmul_module)),
    METH_FASTCALL | METH_KEYWORDS,
    "LUT-accelerated matmul (lossless fallback to torch.matmul)"};

PyMethodDef g_tensor_matmul_def = {
    "matmul",
    reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(py_matmul_method)),
    METH_FASTCALL | METH_KEYWORDS,
    "LUT-accelerated Tensor.matmul"};

PyMethodDef g_tensor_dunder_def = {
    "__matmul__",
    reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(py_matmul_method)),
    METH_FASTCALL | METH_KEYWORDS,
    "LUT-accelerated Tensor.__matmul__"};

py::object make_tensor_matmul_descriptor(bool dunder) {
    py::object torch_mod = py::module_::import("torch");
    py::object tensor_cls = torch_mod.attr("Tensor");
    PyTypeObject* tp = reinterpret_cast<PyTypeObject*>(tensor_cls.ptr());
    PyMethodDef* def = dunder ? &g_tensor_dunder_def : &g_tensor_matmul_def;
    PyObject* descr = PyDescr_NewMethod(tp, def);
    if (descr == nullptr) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(descr);
}

py::object tensor_matmul_descriptor() {
    return make_tensor_matmul_descriptor(false);
}

py::object tensor_dunder_matmul_descriptor() {
    return make_tensor_matmul_descriptor(true);
}

void configure(const std::string& kernel_path, py::list entries) {
    engine().configure(kernel_path, entries);
}

py::dict stats() {
    return engine().stats();
}

void clear_cache() {
    engine().clear_cache();
}

void reset() {
    engine().reset();
}

}  // namespace

PYBIND11_MODULE(_C, m) {
    m.doc() = "Ascend MatMul static tiling LUT runtime (ACL + probe kernel)";
    m.def("configure", &configure, py::arg("kernel_path"), py::arg("entries"));
    m.def("matmul", &lut_matmul,
          py::arg("input"), py::arg("other"), py::arg("out") = c10::nullopt);
    m.def("tensor_matmul_descriptor", &tensor_matmul_descriptor);
    m.def("tensor_dunder_matmul_descriptor", &tensor_dunder_matmul_descriptor);
    m.def("stats", &stats);
    m.def("clear_cache", &clear_cache);
    m.def("reset", &reset);
    PyObject* fast = PyCFunction_NewEx(&g_module_matmul_def, nullptr, nullptr);
    if (fast == nullptr) {
        throw py::error_already_set();
    }
    m.add_object("matmul_fast", py::reinterpret_steal<py::object>(fast));
}
