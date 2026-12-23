import importlib.util
import os
import sys

from setuptools import find_packages, setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

ROOT = os.path.dirname(os.path.abspath(__file__))


def _torch_npu_root():
    spec = importlib.util.find_spec("torch_npu")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "torch_npu is required to build ascend-matmul-lut; "
            "install torch_npu or pass --no-build-isolation in the target env"
        )
    return os.path.abspath(list(spec.submodule_search_locations)[0])


def _cann_root():
    candidates = [
        os.environ.get("ASCEND_HOME_PATH"),
        os.environ.get("ASCEND_TOOLKIT_HOME"),
        "/usr/local/Ascend/cann-9.0.0",
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "include", "acl", "acl.h")):
            return os.path.abspath(c)
    raise RuntimeError(
        "Ascend CANN toolkit headers not found; set ASCEND_HOME_PATH to the CANN root"
    )


torch_npu_root = _torch_npu_root()
cann_root = _cann_root()

include_dirs = [
    os.path.join(cann_root, "include"),
]
library_dirs = [
    os.path.join(torch_npu_root, "lib"),
    os.path.join(cann_root, "lib64"),
]

ext_modules = [
    CppExtension(
        "ascend_matmul_lut._C",
        sources=["csrc/lut_ext.cpp"],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=["torch_npu", "ascendcl"],
        runtime_library_dirs=library_dirs,
        extra_compile_args=["-O3", "-std=c++17"],
        language="c++",
    )
]

setup(
    name="ascend-matmul-lut",
    version="0.1.0",
    description="Static tiling lookup-table runtime for Ascend BF16 MatMul (drop-in torch.matmul patch)",
    long_description=open(os.path.join(ROOT, "README.md"), encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="DiffSBDD tiling study",
    license="MIT",
    packages=find_packages(include=["ascend_matmul_lut", "ascend_matmul_lut.*"]),
    package_data={
        "ascend_matmul_lut": [
            "data/tiling_lookup.json",
            "data/matmul_probe_linked.o",
        ]
    },
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
    zip_safe=False,
)
