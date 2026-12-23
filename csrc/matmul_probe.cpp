#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
using namespace matmul;

static const struct FunLevelKType matmul_probe_kernel_section
    __attribute__((used, section(".ascend.meta.matmul_probe_kernel"))) =
    { { { F_TYPE_KTYPE, sizeof(unsigned int) }, K_TYPE_AIC } };

using A_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using C_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;

constexpr MatmulConfig MM_CFG_NO_PRELOAD = GetMDLConfig(false, false, 0, false, false, false, true);

extern "C" __global__ __aicore__ void matmul_probe_kernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR tilingGM)
{
    if ASCEND_IS_AIV { return; }
    TCubeTiling localTiling;
    {
        const __gm__ uint32_t* src = reinterpret_cast<const __gm__ uint32_t*>(tilingGM);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&localTiling);
        for (int32_t i = 0; i < static_cast<int32_t>(sizeof(TCubeTiling) / sizeof(uint32_t)); ++i) {
            dst[i] = src[i];
        }
    }
    const TCubeTiling* t = &localTiling;
    const int32_t M = t->M;
    const int32_t N = t->N;
    const int32_t Ka = t->Ka;
    const int32_t Kb = t->Kb;
    const int32_t usedCoreNum = t->usedCoreNum;
    const int32_t singleCoreM = t->singleCoreM;
    const int32_t singleCoreN = t->singleCoreN;
    const int32_t singleCoreK = t->singleCoreK;
    const int32_t baseM = t->baseM;
    const int32_t baseN = t->baseN;

    TPipe pipe;
    MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG_NO_PRELOAD> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(t, &pipe);

    GlobalTensor<bfloat16_t> aGlobal;
    GlobalTensor<bfloat16_t> bGlobal;
    GlobalTensor<bfloat16_t> cGlobal;
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(aGM), static_cast<uint64_t>(M) * Ka);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bGM), static_cast<uint64_t>(Kb) * N);
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cGM), static_cast<uint64_t>(M) * N);

    const int32_t gridM = (M + singleCoreM - 1) / singleCoreM;
    const int32_t gridN = (N + singleCoreN - 1) / singleCoreN;
    const int32_t totalTiles = gridM * gridN;

    for (int32_t idx = static_cast<int32_t>(GetBlockIdx()); idx < totalTiles; idx += usedCoreNum) {
        const int32_t mIdx = idx / gridN;
        const int32_t nIdx = idx % gridN;
        const int32_t tileRow = mIdx * singleCoreM;
        const int32_t tileCol = nIdx * singleCoreN;
        const int32_t curM = (M - tileRow < singleCoreM) ? (M - tileRow) : singleCoreM;
        const int32_t curN = (N - tileCol < singleCoreN) ? (N - tileCol) : singleCoreN;
        for (int32_t mSub = 0; mSub < curM; mSub += baseM) {
            const int32_t blockM = (curM - mSub < baseM) ? (curM - mSub) : baseM;
            for (int32_t nSub = 0; nSub < curN; nSub += baseN) {
                const int32_t blockN = (curN - nSub < baseN) ? (curN - nSub) : baseN;
                const uint64_t offA = static_cast<uint64_t>(tileRow + mSub) * Ka;
                const uint64_t offB = static_cast<uint64_t>(tileCol + nSub);
                const uint64_t offC = static_cast<uint64_t>(tileRow + mSub) * N
                                    + static_cast<uint64_t>(tileCol + nSub);
                mm.SetSingleShape(blockM, blockN, singleCoreK);
                mm.SetTensorA(aGlobal[offA], false);
                mm.SetTensorB(bGlobal[offB], false);
                mm.Iterate();
                mm.GetTensorC(cGlobal[offC], 0);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    SetAtomicNone();
    mm.SetHF32(false, 0);
    mm.End();
}
