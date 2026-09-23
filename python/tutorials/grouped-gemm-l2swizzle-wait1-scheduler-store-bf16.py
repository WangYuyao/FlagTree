"""
Grouped GEMM TMA+WGMMA 插桩版本
================================
在 producer/consumer 关键 barrier 前后插入 globaltimer，
只对 pid==0 的前 TRACE_ITERS 轮打点，最小化对 pipeline 的干扰。
"""

from typing import Optional
import sys
import torch
import numpy as np

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor

# Import CUTLASS grouped GEMM
sys.path.insert(0, "/data/yywang/docker_home_for_this_container/cutlass_triton_grouped_gemm")
from grouped_gemm import GroupedGemmBF16, column_major_empty

# Import the built DeepGEMM extension.
DEEPGEMM_BUILD_DIR = (
    "/data/yywang/docker_home_for_this_container/DeepGEMM/"
    "build/lib.linux-x86_64-cpython-312"
)
sys.path.insert(0, DEEPGEMM_BUILD_DIR)
import deep_gemm

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# L2 cache size for H100 is ~50MB, allocate larger buffer to flush it
_l2_cache_flush_buffer = None

def flush_l2_cache():
    """Flush L2 cache by reading a large buffer."""
    global _l2_cache_flush_buffer
    if _l2_cache_flush_buffer is None:
        # Allocate 100MB buffer (2x L2 size to ensure full flush)
        _l2_cache_flush_buffer = torch.empty(100 * 1024 * 1024 // 4, dtype=torch.float32, device=DEVICE)
    # Force memory read to flush L2
    _ = _l2_cache_flush_buffer.sum()
    torch.cuda.synchronize()


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_tma():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def num_sms():
    if is_cuda():
        return torch.cuda.get_device_properties("cuda").multi_processor_count
    return 148


# =====================================================================
# Producer: TMA copy with timestamp instrumentation
# =====================================================================
@triton.jit
def grouped_matmul_scheduler(
    group_m_prefix, group_size,
    NUM_SM: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    N: tl.constexpr,
    scheduler_slot,
    full_scheduler,
    empty_scheduler
):
        tile_idx = tl.program_id(0)
        last_problem_end = 0
        count = 0
    
        for g in range(group_size):    
            am_start = tl.load(group_m_prefix + g)
            gm = tl.load(group_m_prefix + g + 1) - am_start
            num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
            num_n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
            num_tiles = num_m_tiles * num_n_tiles
    
            if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
    
                    tile_idx_in_gemm = tile_idx - last_problem_end
                    num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                    group_id = tile_idx_in_gemm // num_pid_in_group
                    first_pid_m = group_id * GROUP_SIZE_M
                    group_size_m = min(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                    pid_in_group = tile_idx_in_gemm % num_pid_in_group
                    tile_m_idx = first_pid_m + (pid_in_group % group_size_m)
                    tile_n_idx = pid_in_group // group_size_m
    
                    buf = count % NUM_SCHEDULER_STAGES
                    phase = (count // NUM_SCHEDULER_STAGES) & 1

                    tle.gpu.barrier_wait(empty_scheduler[buf], phaseIdx=phase)

                    slot = scheduler_slot.slot(buf)
                    tile_m_idx_ptr = tle.gpu.local_ptr(slot, (0,))
                    tile_n_idx_ptr = tle.gpu.local_ptr(slot, (1,))
                    group_idx_ptr = tle.gpu.local_ptr(slot, (2,))
                    valid_ptr = tle.gpu.local_ptr(slot, (3,))

                    tl.store(tile_m_idx_ptr, tile_m_idx)
                    tl.store(tile_n_idx_ptr, tile_n_idx)
                    tl.store(group_idx_ptr, g)
                    tl.store(valid_ptr, 1)

                    tle.gpu.barrier_arrive(full_scheduler[buf], phaseIdx=phase)
                    count += 1
    
                    tile_idx += NUM_SM
    
    
            last_problem_end = last_problem_end + num_tiles

        buf = count % NUM_SCHEDULER_STAGES
        phase = (count // NUM_SCHEDULER_STAGES) & 1
        
        tle.gpu.barrier_wait(empty_scheduler[buf], phaseIdx=phase)
        
        slot = scheduler_slot.slot(buf)
        valid_ptr = tle.gpu.local_ptr(slot, (3,))
        tl.store(valid_ptr, 0)
        tle.gpu.barrier_arrive(full_scheduler[buf], phaseIdx=phase)

@triton.jit
def next_tile_valid(
    scheduler_count,
    full_scheduler,
    scheduler_slot,
    NUM_SCHEDULER_STAGES: tl.constexpr,
):
    buf = scheduler_count % NUM_SCHEDULER_STAGES
    phase = (scheduler_count // NUM_SCHEDULER_STAGES) & 1
    tle.gpu.barrier_wait(full_scheduler[buf], phaseIdx=phase)
    slot = scheduler_slot.slot(buf)
    valid_ptr = tle.gpu.local_ptr(slot, (3,))
    valid = tl.load(valid_ptr)
    return valid != 0

@triton.jit
def grouped_matmul_tma_hostDesc_producer(
    a_desc, b_desc,
    group_m_prefix,
    NUM_STAGES: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    a_slots, b_slots,
    full_a, empty_a, full_b, empty_b,
    scheduler_slot,
    full_scheduler,
):

    scheduler_count = 0
    write_count = 0
    while (next_tile_valid(
        scheduler_count, full_scheduler, scheduler_slot, NUM_SCHEDULER_STAGES)):

        scheduler_buf = scheduler_count % NUM_SCHEDULER_STAGES

        slot = scheduler_slot.slot(scheduler_buf)
        tile_m_idx_ptr = tle.gpu.local_ptr(slot, (0,))
        tile_n_idx_ptr = tle.gpu.local_ptr(slot, (1,))
        group_idx_ptr = tle.gpu.local_ptr(slot, (2,))

        tile_m_idx = tl.load(tile_m_idx_ptr)
        tile_n_idx = tl.load(tile_n_idx_ptr)
        g = tl.load(group_idx_ptr)

        am_start = tl.load(group_m_prefix + g)
        bn_start = g * N
        row_a = am_start + tile_m_idx * BLOCK_SIZE_M
        row_b = bn_start + tile_n_idx * BLOCK_SIZE_N
        k = K
        for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
            buf = write_count % NUM_STAGES
            phase = (write_count // NUM_STAGES) & 1

            tle.gpu.barrier_wait(empty_a[buf], phaseIdx=phase)
            tle.gpu.barrier_wait(empty_a[buf+NUM_STAGES], phaseIdx=phase)
            tle.gpu.barrier_wait(empty_b[buf], phaseIdx=phase)

            # K-tile column coordinate, shared by A and B.
            col_k = kk * BLOCK_SIZE_K

            # Upper half of the M block -> slot buf.
            tle.gpu.copy(
                a_desc, a_slots.slot(buf),
                [BLOCK_SIZE_M // 2, BLOCK_SIZE_K],
                [row_a, col_k],
                barrier=full_a[buf],
            )
            tle.gpu.copy(
                b_desc, b_slots.slot(buf),
                [BLOCK_SIZE_N, BLOCK_SIZE_K],
                [row_b, col_k],
                barrier=full_b[buf],
            )
            # Lower half of the M block -> slot buf + NUM_STAGES.
            tle.gpu.copy(
                a_desc, a_slots.slot(buf+NUM_STAGES),
                [BLOCK_SIZE_M // 2, BLOCK_SIZE_K],
                [row_a + BLOCK_SIZE_M // 2, col_k],
                barrier=full_a[buf+NUM_STAGES],
            )

            write_count += 1

        scheduler_count += 1



# =====================================================================
# Consumer: WGMMA with timestamp instrumentation
# =====================================================================
@triton.jit
def grouped_matmul_wgmma_consumer6(
    c_desc,
    group_m_prefix,
    NUM_STAGES: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    NUM_STORE_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FRAGMENT_SIZE_N: tl.constexpr,
    K: tl.constexpr,
    a_slots, b_slots,
    full_a, empty_a, full_b, empty_b,
    scheduler_slots,
    full_scheduler, empty_scheduler,
    store_slots,
    cid: tl.constexpr,
):
    dtype = tl.bfloat16
    read_count = 0
    scheduler_count = 0

    while(next_tile_valid(
            scheduler_count, full_scheduler, scheduler_slots, NUM_SCHEDULER_STAGES)):

        accumulator = tl.zeros((BLOCK_SIZE_M//2, BLOCK_SIZE_N), dtype=tl.float32)

        buf = read_count % NUM_STAGES
        phase = (read_count // NUM_STAGES) & 1

        tle.gpu.barrier_wait(full_a[buf + cid * NUM_STAGES], phaseIdx=phase)
        tle.gpu.barrier_wait(full_b[buf], phaseIdx=phase)

        accumulator = tle.gpu.wgmma(a_slots.slot(buf + cid * NUM_STAGES), b_slots.slot(buf), accumulator, trans_b=True)

        read_count += 1

        k = K
        for kk in range(1, tl.cdiv(k, BLOCK_SIZE_K)):

            buf = read_count % NUM_STAGES
            phase = (read_count // NUM_STAGES) & 1

            tle.gpu.barrier_wait(full_a[buf + cid * NUM_STAGES], phaseIdx=phase)
            tle.gpu.barrier_wait(full_b[buf], phaseIdx=phase)

            accumulator = tle.gpu.wgmma(a_slots.slot(buf + cid * NUM_STAGES), b_slots.slot(buf), accumulator, trans_b=True)
            accumulator = tle.gpu.wgmma_wait(1, accumulator)

            last_buf = (read_count - 1) % NUM_STAGES
            last_phase = ((read_count - 1) // NUM_STAGES) & 1

            tle.gpu.barrier_arrive(empty_a[last_buf + cid * NUM_STAGES], phaseIdx=last_phase)
            tle.gpu.barrier_arrive(empty_b[last_buf], phaseIdx=last_phase)

            read_count += 1

        accumulator = tle.gpu.wgmma_wait(0, accumulator)

        last_buf = (read_count - 1) % NUM_STAGES
        last_phase = ((read_count - 1) // NUM_STAGES) & 1

        tle.gpu.barrier_arrive(empty_a[last_buf + cid * NUM_STAGES], phaseIdx=last_phase)
        tle.gpu.barrier_arrive(empty_b[last_buf], phaseIdx=last_phase)

        scheduler_buf = scheduler_count % NUM_SCHEDULER_STAGES
        scheduler_phase = (scheduler_count // NUM_SCHEDULER_STAGES) & 1

        scheduler_slot = scheduler_slots.slot(scheduler_buf)
        tile_m_idx_ptr = tle.gpu.local_ptr(scheduler_slot, (0,))
        tile_n_idx_ptr = tle.gpu.local_ptr(scheduler_slot, (1,))
        group_idx_ptr = tle.gpu.local_ptr(scheduler_slot, (2,))

        tile_m_idx = tl.load(tile_m_idx_ptr)
        tile_n_idx = tl.load(tile_n_idx_ptr)
        g = tl.load(group_idx_ptr)

        cm_start = tl.load(group_m_prefix + g)
        offs_cm = cm_start + tile_m_idx * BLOCK_SIZE_M + cid * (BLOCK_SIZE_M // 2)
        # offs_cn = tile_n_idx * BLOCK_SIZE_N

        c = accumulator.to(dtype)
        # c_desc.store([offs_cm, offs_cn], c)


        # for nn in range(0, tl.cdiv(BLOCK_SIZE_N, FRAGMENT_SIZE_N)):
        for nn in tl.range(0, tl.cdiv(BLOCK_SIZE_N, FRAGMENT_SIZE_N), num_stages=3):
        # for nn in tl.static_range(0, (BLOCK_SIZE_N + FRAGMENT_SIZE_N - 1) // FRAGMENT_SIZE_N, num_stages=3):

            slot_idx = nn % NUM_STORE_STAGES
            store_slot = store_slots.slot(slot_idx).slot(cid)
            store_slot_ptr = tle.gpu.local_ptr(store_slot)
            c_frag = tle.extract_tile(
                c,
                [0, nn],
                [BLOCK_SIZE_M // 2, FRAGMENT_SIZE_N],
                )
            tl.store(store_slot_ptr, c_frag)
                    
            # offs_cm = cm_start + tile_m_idx * BLOCK_SIZE_M + cid * (BLOCK_SIZE_M // 2)
            offs_cn = tile_n_idx * BLOCK_SIZE_N + nn * FRAGMENT_SIZE_N
            tle.gpu.copy(
                store_slot, 
                c_desc, 
                [BLOCK_SIZE_M // 2, FRAGMENT_SIZE_N], 
                [offs_cm, offs_cn]
                )

            



        tle.gpu.barrier_arrive(empty_scheduler[scheduler_buf], phaseIdx=scheduler_phase)
        scheduler_count += 1


# =====================================================================
# Kernel entry (TMA + WGMMA warp-specialized)
# =====================================================================
# Fixed tile geometry for the warp-specialized path. Shared by the autotune
# config below and by the host code that builds the TMA descriptors, so both
# sides agree on the descriptor block_shape.
WS_BLOCK_M = 128
WS_BLOCK_N = 256
WS_BLOCK_K = 64
WS_FRAGMENT_SIZE_N = 32
WS_NUM_STAGES = 4
WS_NUM_SCHEDULER_STAGES = 4
WS_NUM_STORE_STAGES = 4

wgmma_configs = [
    triton.Config(
        {
            'BLOCK_SIZE_M': WS_BLOCK_M,
            'BLOCK_SIZE_N': WS_BLOCK_N,
            'BLOCK_SIZE_K': WS_BLOCK_K,
            'NUM_STAGES': WS_NUM_STAGES,
            'NUM_SCHEDULER_STAGES': WS_NUM_SCHEDULER_STAGES,
            'NUM_STORE_STAGES': WS_NUM_STORE_STAGES,
            'GROUP_SIZE_M': 16,  # Optimized from 8 (ratio 3.34→2.80, -16%)
            'FRAGMENT_SIZE_N': WS_FRAGMENT_SIZE_N,
        },
        num_warps=4,
        
    )
]
@triton.autotune(
    wgmma_configs,
    key=['group_size'],
)
@triton.jit
def grouped_matmul_tma_wgmma_hostDesc_kernel(
    a_desc, b_desc, c_desc,
    group_m_prefix, group_size,
    NUM_SM: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    NUM_STORE_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    FRAGMENT_SIZE_N: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    dtype = tl.bfloat16
    a_smem = tle.gpu.alloc(
        [NUM_STAGES*2, BLOCK_SIZE_M//2, BLOCK_SIZE_K],
        dtype=dtype, layout=None, scope=tle.gpu.smem,
    )
    b_smem = tle.gpu.alloc(
        [NUM_STAGES, BLOCK_SIZE_N, BLOCK_SIZE_K],
        dtype=dtype, layout=None, scope=tle.gpu.smem,
    )
    scheduler_smem = tle.gpu.alloc(
        [NUM_SCHEDULER_STAGES, 4],
        dtype=tl.int32, layout=None, scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    store_smem = tle.gpu.alloc(
        [NUM_STORE_STAGES, 2, BLOCK_SIZE_M//2, FRAGMENT_SIZE_N],
        dtype=dtype, layout=None, scope=tle.gpu.smem,
    )

    empty_a = tle.gpu.alloc_barriers(num_barriers=NUM_STAGES*2, init=tle.gpu.READY)
    empty_b = tle.gpu.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=2, init=tle.gpu.READY)
    empty_scheduler = tle.gpu.alloc_barriers(num_barriers=NUM_SCHEDULER_STAGES, arrive_count=2, init=tle.gpu.READY)
    full_a = tle.gpu.alloc_barriers(
        num_barriers=NUM_STAGES*2, arrive_count=1,
        expect_bytes=(BLOCK_SIZE_M // 2 * BLOCK_SIZE_K) * 2,
    )
    full_b = tle.gpu.alloc_barriers(
        num_barriers=NUM_STAGES, arrive_count=1,
        expect_bytes=(BLOCK_SIZE_N * BLOCK_SIZE_K) * 2,
    )
    full_scheduler = tle.gpu.alloc_barriers(num_barriers=NUM_SCHEDULER_STAGES)


    tle.gpu.warp_specialize(
        [
            (
                grouped_matmul_wgmma_consumer6,
                (
                    c_desc,
                    group_m_prefix,
                    NUM_STAGES, NUM_SCHEDULER_STAGES, NUM_STORE_STAGES,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                    FRAGMENT_SIZE_N,
                    K,
                    a_smem, b_smem,
                    full_a, empty_a, full_b, empty_b,
                    scheduler_smem,
                    full_scheduler, empty_scheduler,
                    store_smem,
                    0,
                ),
            ),
            (
                grouped_matmul_wgmma_consumer6,
                (
                    c_desc,
                    group_m_prefix,
                    NUM_STAGES, NUM_SCHEDULER_STAGES, NUM_STORE_STAGES,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                    FRAGMENT_SIZE_N,
                    K,
                    a_smem, b_smem,
                    full_a, empty_a, full_b, empty_b,
                    scheduler_smem,
                    full_scheduler, empty_scheduler,
                    store_smem,
                    1,
                ),
            ),
            (
                grouped_matmul_tma_hostDesc_producer,
                (
                    a_desc, b_desc,
                    group_m_prefix,
                    NUM_STAGES, NUM_SCHEDULER_STAGES,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                    N, K,
                    a_smem, b_smem,
                    full_a, empty_a, full_b, empty_b,
                    scheduler_smem,
                    full_scheduler,
                ),
            ),
            (
                grouped_matmul_scheduler,
                (
                    group_m_prefix, group_size,
                    NUM_SM,
                    NUM_SCHEDULER_STAGES,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                    GROUP_SIZE_M,
                    N,
                    scheduler_smem,
                    full_scheduler,
                    empty_scheduler,
                ),
            ),
        ],
        [4, 1, 1],
        [192, 32, 32],
    )
        

# =====================================================================
# TMA-only kernel (no warp specialization)
# =====================================================================
# Fixed tile geometry for the TMA-only path. The host-built descriptors carry a
# fixed block_shape, so the kernel's BLOCK_SIZE_* must match it -> single config
# (like the warp-specialized path), not an autotune sweep.
TMA_BLOCK_M = 128
TMA_BLOCK_N = 256
TMA_BLOCK_K = 64

import os


def _group_size_m_candidates():
    # For A/B L2 comparison: GROUP_SIZE_M_FORCE pins the swizzle super-block
    # width to a single value so the kernel compiles with exactly that mapping.
    #   GROUP_SIZE_M_FORCE=1  -> row-major (no swizzle) baseline
    #   GROUP_SIZE_M_FORCE=8  -> fixed swizzle width, no autotune sweep
    # Unset -> autotune over the candidate set and pick the fastest.
    forced = os.environ.get("GROUP_SIZE_M_FORCE")
    if forced is not None:
        return (int(forced),)
    return (1, 4, 8, 16)


tma_configs = [
    triton.Config(
        {
            'BLOCK_SIZE_M': TMA_BLOCK_M,
            'BLOCK_SIZE_N': TMA_BLOCK_N,
            'BLOCK_SIZE_K': TMA_BLOCK_K,
            'GROUP_SIZE_M': gm,
        },
        num_stages=3, num_warps=8,
    )
    for gm in _group_size_m_candidates()
]


@triton.autotune(
    tma_configs,
    key=['group_size'],
)
@triton.jit
def grouped_matmul_tma_kernel(
    a_desc, b_desc, c_desc,
    group_m_prefix, group_size,
    NUM_SM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    dtype = tl.bfloat16
    # Host-built descriptors over the WHOLE stacked buffers, viewed as 2-D:
    #   a_desc.shape == [ΣM, K], b_desc.shape == [ΣN, K], c_desc.shape == [ΣM, N].
    # MoE assumption: every expert shares N and K (compile-time constants); only
    # M varies per group. group_m_prefix is the M prefix-sum, so group g's A/C
    # rows are [prefix[g], prefix[g+1]) and its B rows start at g * N.
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for g in range(group_size):
        am_start = tl.load(group_m_prefix + g)
        gm = tl.load(group_m_prefix + g + 1) - am_start
        bn_start = g * N
        num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
        num_n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles
        if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
                k = K
                tile_idx_in_gemm = tile_idx - last_problem_end
                # L2 super-block swizzle (group-relative, never crosses experts).
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                group_id = tile_idx_in_gemm // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = min(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                pid_in_group = tile_idx_in_gemm % num_pid_in_group
                tile_m_idx = first_pid_m + (pid_in_group % group_size_m)
                tile_n_idx = pid_in_group // group_size_m

                # Absolute row coordinates in each descriptor's frame.
                offs_am = am_start + tile_m_idx * BLOCK_SIZE_M
                offs_bn = bn_start + tile_n_idx * BLOCK_SIZE_N

                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
                    a = a_desc.load([offs_am, kk * BLOCK_SIZE_K])
                    b = b_desc.load([offs_bn, kk * BLOCK_SIZE_K])
                    accumulator += tl.dot(a, b.T)

                offs_cm = am_start + tile_m_idx * BLOCK_SIZE_M
                offs_cn = tile_n_idx * BLOCK_SIZE_N

                c = accumulator.to(dtype)
                c_desc.store([offs_cm, offs_cn], c)

                tile_idx += NUM_SM

        last_problem_end = last_problem_end + num_tiles



# =====================================================================
# Host launch + timeline visualization
# =====================================================================
def group_gemm_cutlass_fn(group_A, group_B):
    """CUTLASS grouped GEMM implementation."""
    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    # Convert to column-major format for CUTLASS
    group_A_col = []
    group_B_col = []
    group_C_col = []
    group_D_col = []

    for i in range(group_size):
        A, B = group_A[i], group_B[i]
        M, K = A.shape
        N, K_b = B.shape
        assert K == K_b, f"K mismatch at group {i}: {K} vs {K_b}"

        # CUTLASS expects:
        #   A[M,K] with stride (K,1) - row major
        #   B[K,N] with stride (1,K) - column major
        #   C[M,N] with stride (1,M) - column major (input for beta*C)
        #   D[M,N] with stride (1,M) - column major (output)
        # Our input: A[M,K] row-major, B[N,K] row-major

        A_cutlass = A.contiguous()  # [M,K] stride (K,1) ✓

        # For B: we have B[N,K] row-major, need B[K,N] column-major
        B_cutlass = column_major_empty((K, N), device=A.device, dtype=torch.bfloat16)
        B_cutlass.copy_(B.T)  # B.T is [K,N] row-major, copy to column-major storage

        # C is used for beta*C term, with beta=0 we can use dummy
        C_cutlass = column_major_empty((M, N), device=A.device, dtype=torch.bfloat16)

        # D is the actual output
        D_cutlass = column_major_empty((M, N), device=A.device, dtype=torch.bfloat16)

        group_A_col.append(A_cutlass)
        group_B_col.append(B_cutlass)
        group_C_col.append(C_cutlass)
        group_D_col.append(D_cutlass)

    # Run CUTLASS grouped GEMM: D = alpha*A@B + beta*C
    with GroupedGemmBF16(group_A_col, group_B_col, group_C_col, group_D_col,
                     alpha=1.0, beta=0.0) as gemm:
        gemm.run()

    # Convert output back to row-major
    group_C = []
    for D_col in group_D_col:
        # D_col is [M,N] column-major with stride (1,M)
        # Convert to row-major [M,N] with stride (N,1)
        M, N = D_col.shape
        C_row = torch.empty(M, N, device=D_col.device, dtype=D_col.dtype)
        C_row.copy_(D_col)
        group_C.append(C_row)

    return group_C


def group_gemm_tma_wgmma_fn(group_A, group_B):
    assert supports_tma()
    assert len(group_A) == len(group_B)
    assert len(group_A) > 0, "grouped GEMM requires at least one group"
    group_size = len(group_A)
    torch_dtype = torch.bfloat16

    for i, (a, b) in enumerate(zip(group_A, group_B)):
        assert a.dtype == torch_dtype, f"group {i}: A has {a.dtype}, expected {torch_dtype}"
        assert b.dtype == torch_dtype, f"group {i}: B has {b.dtype}, expected {torch_dtype}"

    g_sizes, group_C = [], []

    # Compute offsets and total sizes for contiguous C allocation
    total_elements_C = 0
    offset_C_list = []

    for i in range(group_size):
        A, B = group_A[i], group_B[i]
        assert A.shape[1] == B.shape[1]
        M, K = A.shape
        N, K = B.shape
        g_sizes += [M, N, K]
        offset_C_list.append(total_elements_C)
        total_elements_C += M * N

    # Allocate contiguous C block
    block_C = torch.empty(total_elements_C, device=DEVICE, dtype=torch_dtype)
    for i in range(group_size):
        M = g_sizes[i * 3]
        N = g_sizes[i * 3 + 1]
        group_C.append(block_C[offset_C_list[i] : offset_C_list[i] + M * N].view(M, N))

    # M prefix-sum for the WS path: length group_size+1, prefix[0]=0,
    # prefix[g+1]=prefix[g]+M_g. An empty group (M_g==0) leaves the value
    # unchanged, so group g's A rows are [prefix[g], prefix[g+1]).
    m_prefix = [0]
    for i in range(group_size):
        m_prefix.append(m_prefix[-1] + g_sizes[i * 3])
    d_g_m_prefix = torch.tensor(m_prefix, dtype=torch.int32, device=DEVICE)

    # ---- Host-built TMA descriptors over the WHOLE stacked A / B buffers ----
    # The single-descriptor design requires a common K across groups (so the
    # stacked buffer has a uniform row stride == K).
    total_M = sum(group_A[i].shape[0] for i in range(group_size))
    total_N = sum(group_B[i].shape[0] for i in range(group_size))
    K = group_A[0].shape[1]
    for i in range(group_size):
        assert group_A[i].shape[1] == K and group_B[i].shape[1] == K, \
            "single-descriptor path requires all groups to share the same K"
    a_desc = TensorDescriptor(
        group_A[0], shape=[total_M, K], strides=[K, 1],
        block_shape=[WS_BLOCK_M // 2, WS_BLOCK_K],
    )
    b_desc = TensorDescriptor(
        group_B[0], shape=[total_N, K], strides=[K, 1],
        block_shape=[WS_BLOCK_N, WS_BLOCK_K],
    )
    # Host-built C descriptor over the WHOLE stacked [ΣM, N] output buffer.
    # Consumers write with absolute row coordinates (group base + tile offset).
    # Each consumer stores a half M-block, so block_shape M is WS_BLOCK_M // 2.
    N = group_B[0].shape[0]
    c_desc = TensorDescriptor(
        block_C.view(total_M, N), shape=[total_M, N], strides=[N, 1],
        block_shape=[WS_BLOCK_M // 2, WS_FRAGMENT_SIZE_N],
    )

    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)
    triton.set_allocator(alloc_fn)
    

    
    grid = lambda META: (META['NUM_SM'],)
    N = group_B[0].shape[0]
    for i in range(group_size):
        assert group_B[i].shape[0] == N, \
            "single-descriptor MoE path requires all experts to share the same N"
    grouped_matmul_tma_wgmma_hostDesc_kernel[grid](
        a_desc, b_desc, c_desc,
        d_g_m_prefix, group_size,
        NUM_SM=num_sms(),
        N=N,
        K=K,
    )
    torch.cuda.synchronize()

    return group_C


# =====================================================================
# Main: setup data + run
# =====================================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-check", action="store_true",
                        help="Run the BF16 correctness test, then exit")
    parser.add_argument("--only-throughput", action="store_true",
                        help="Only run TMA throughput test (skip kernel4 and benchmarks)")
    parser.add_argument("--only-bench", action="store_true",
                        help="Only run benchmarks (skip per-iter trace)")
    parser.add_argument("--l2-probe", action="store_true",
                        help="Launch a single clean large GEMM (for ncu L2 profiling), then exit")
    parser.add_argument("--probe-m", type=int, default=8192, help="per-expert M for --l2-probe")
    parser.add_argument("--probe-n", type=int, default=8192, help="N for --l2-probe")
    parser.add_argument("--probe-k", type=int, default=8192, help="K for --l2-probe")
    parser.add_argument("--probe-groups", type=int, default=4, help="expert count for --l2-probe")
    parser.add_argument("--probe-m-list", type=str, default="",
                        help="comma-separated per-expert M list; overrides --probe-m/--probe-groups "
                             "so --l2-probe reproduces an exact unbalanced benchmark shape")
    parser.add_argument("--probe-repeat", type=int, default=1,
                        help="number of target launches for --l2-probe (after 1 warmup). "
                             "ncu profiles each; use --launch-skip 1 --launch-count N to grab them")
    args = parser.parse_args()

    torch_dtype = torch.bfloat16
    benchmark_line_vals = ["cublas", "deepgemm", "cutlass", "triton-tma", "triton-tma-wgmma"]
    benchmark_line_names = ["cuBLAS", "DeepGEMM", "CUTLASS BF16", "Triton TMA", "Triton TMA+WGMMA"]
    benchmark_styles = [("green", "-"), ("blue", "-"), ("orange", "-"), ("red", "-"), ("purple", "-")]

    assert supports_tma(), "This script requires SM90+ (H100/H200)"

    # =====================================================================
    # L2 probe: one clean large GEMM for ncu profiling.
    # Launch #1 = warmup (compile/autotune), launch #2 = the target to profile.
    # Use with:  ncu --launch-skip 1 --launch-count 1 --cache-control all ...
    # =====================================================================
    if args.l2_probe:
        N, K = args.probe_n, args.probe_k
        # Per-expert M list. --probe-m-list wins (exact unbalanced shape);
        # otherwise --probe-m broadcast to --probe-groups experts (uniform).
        if args.probe_m_list.strip():
            m_list = [int(x) for x in args.probe_m_list.split(",") if x.strip()]
        else:
            m_list = [args.probe_m] * args.probe_groups
        gs = len(m_list)
        assert gs > 0, "need at least one group"
        print(f"[L2 probe] group_size={gs}, per-expert M={m_list}, N={N}, K={K}")

        # Contiguous stacked buffers over the (possibly unbalanced) M list.
        total_M = sum(m_list)
        block_A = torch.rand(total_M * K, device=DEVICE, dtype=torch_dtype)
        block_B = torch.rand(gs * N * K, device=DEVICE, dtype=torch_dtype)

        group_A, group_B_T = [], []
        off_A, off_B = 0, 0
        for M in m_list:
            group_A.append(block_A[off_A: off_A + M * K].view(M, K))
            group_B_T.append(block_B[off_B: off_B + N * K].view(N, K))
            off_A += M * K
            off_B += N * K

        # launch #1: warmup (triggers JIT compile + autotune)
        _ = group_gemm_tma_wgmma_fn(group_A, group_B_T)
        torch.cuda.synchronize()
        # launches #2..#(1+repeat): the clean targets that ncu profiles.
        # ncu grabs them with --launch-skip 1 --launch-count <repeat>.
        for _ in range(max(1, args.probe_repeat)):
            _ = group_gemm_tma_wgmma_fn(group_A, group_B_T)
            torch.cuda.synchronize()
        sys.exit(0)

    # MoE single-descriptor path: N and K must be uniform across experts,
    # only M (tokens routed to each expert) varies.
    group_m = [1024, 512, 256, 128]
    # group_n = [1024, 1024, 1024, 1024]
    # group_k = [1024, 1024, 1024, 1024]
    group_n = [4096, 4096, 4096, 4096]
    group_k = [4096, 4096, 4096, 4096]

    # Allocate contiguous memory blocks for all groups (like CUTLASS style)
    total_elements_A = sum(group_m[i] * group_k[i] for i in range(len(group_m)))
    total_elements_B = sum(group_n[i] * group_k[i] for i in range(len(group_m)))

    block_A = torch.rand(total_elements_A, device=DEVICE, dtype=torch_dtype)
    block_B = torch.rand(total_elements_B, device=DEVICE, dtype=torch_dtype)

    group_A = []
    group_B_T = []
    offset_A = 0
    offset_B = 0
    for i in range(len(group_m)):
        M, N, K = group_m[i], group_n[i], group_k[i]
        A = block_A[offset_A : offset_A + M * K].view(M, K)
        B_T = block_B[offset_B : offset_B + N * K].view(N, K)
        group_A.append(A)
        group_B_T.append(B_T)
        offset_A += M * K
        offset_B += N * K

    # =====================================================================
    # Original kernel4 test
    # =====================================================================
    # warmup (trigger autotune)
    print(f"\n[Warmup] Running Triton TMA+WGMMA kernel (BF16)...")
    _ = group_gemm_tma_wgmma_fn(group_A, group_B_T)

    print("\n[Warmup] Running CUTLASS BF16 kernel...")
    _ = group_gemm_cutlass_fn(group_A, group_B_T)

    # Correctness uses an FP32 accumulation reference, then rounds to the
    # requested output dtype. This makes the BF16 check independent of the
    # precision selected internally by torch.matmul for BF16 inputs.
    print(f"\n[Check] Verifying BF16 correctness...")
    tri_out = group_gemm_tma_wgmma_fn(group_A, group_B_T)
    cutlass_out = group_gemm_cutlass_fn(group_A, group_B_T)
    atol = 2e-2 if torch_dtype == torch.bfloat16 else 1e-2
    rtol = 2e-2 if torch_dtype == torch.bfloat16 else 1e-2
    all_passed = True

    for i in range(len(group_m)):
        ref = torch.matmul(group_A[i].float(), group_B_T[i].float().T).to(torch_dtype)

        if tri_out[i].dtype != torch_dtype:
            print(f"  Problem {i} (Triton): FAIL (dtype={tri_out[i].dtype})")
            all_passed = False
        elif torch.allclose(ref, tri_out[i], atol=atol, rtol=rtol):
            print(f"  Problem {i} (Triton): PASS")
        else:
            max_diff = (ref - tri_out[i]).abs().max().item()
            print(f"  Problem {i} (Triton): FAIL (max_diff={max_diff:.6f})")
            all_passed = False

        if cutlass_out is not None:
            if torch.allclose(ref, cutlass_out[i], atol=atol, rtol=rtol):
                print(f"  Problem {i} (CUTLASS): PASS")
            else:
                max_diff = (ref - cutlass_out[i]).abs().max().item()
                print(f"  Problem {i} (CUTLASS): FAIL (max_diff={max_diff:.6f})")
                all_passed = False

    if not all_passed:
        raise AssertionError(f"BF16 grouped GEMM correctness check failed")
    if args.only_check:
        sys.exit(0)

    # =====================================================================
    # Benchmarking
    # =====================================================================

    def make_tma_descs(block_A, block_B, block_C, total_M, total_N, N, K):
        # Host-built descriptors over the WHOLE stacked buffers for the TMA-only
        # path (full BLOCK_M tile, no warp-split half-block).
        a_desc = TensorDescriptor(
            block_A.view(total_M, K), shape=[total_M, K], strides=[K, 1],
            block_shape=[TMA_BLOCK_M, TMA_BLOCK_K],
        )
        b_desc = TensorDescriptor(
            block_B.view(total_N, K), shape=[total_N, K], strides=[K, 1],
            block_shape=[TMA_BLOCK_N, TMA_BLOCK_K],
        )
        c_desc = TensorDescriptor(
            block_C.view(total_M, N), shape=[total_M, N], strides=[N, 1],
            block_shape=[TMA_BLOCK_M, TMA_BLOCK_N],
        )
        return a_desc, b_desc, c_desc

    def triton_tma_perf_fn(a_desc, b_desc, c_desc, m_prefix, group_size, N, K):
        flush_l2_cache()  # Flush L2 before each Triton kernel call
        grid = lambda META: (META['NUM_SM'],)
        grouped_matmul_tma_kernel[grid](
            a_desc, b_desc, c_desc,
            m_prefix, group_size,
            NUM_SM=num_sms(),
            N=N, K=K,
        )

    def make_abc_descs(block_A, block_B, block_C, total_M, total_N, N, K):
        # Single descriptor over the whole stacked buffer, viewed as [rows, K].
        a_desc = TensorDescriptor(
            block_A.view(total_M, K), shape=[total_M, K], strides=[K, 1],
            block_shape=[WS_BLOCK_M // 2, WS_BLOCK_K],
        )
        b_desc = TensorDescriptor(
            block_B.view(total_N, K), shape=[total_N, K], strides=[K, 1],
            block_shape=[WS_BLOCK_N, WS_BLOCK_K],
        )
        # C descriptor over the whole stacked [ΣM, N] output buffer.
        c_desc = TensorDescriptor(
            block_C.view(total_M, N), shape=[total_M, N], strides=[N, 1],
            block_shape=[WS_BLOCK_M // 2, WS_FRAGMENT_SIZE_N],
        )
        return a_desc, b_desc, c_desc

    def triton_tma_wgmma_perf_fn(a_desc, b_desc, c_desc, m_prefix, group_size, N, K):
        flush_l2_cache()  # Flush L2 before each Triton kernel call
        grid = lambda META: (META['NUM_SM'],)
        grouped_matmul_tma_wgmma_hostDesc_kernel[grid](
            a_desc, b_desc, c_desc,
            m_prefix, group_size,
            NUM_SM=num_sms(),
            N=N,
            K=K,
        )


    def torch_perf_fn(group_A, group_B):
        flush_l2_cache()  # Flush L2 before cuBLAS
        for a, b in zip(group_A, group_B):
            torch.matmul(a, b)

    def prepare_cutlass_data(group_A, group_B):
        """Prepare CUTLASS-format data once, reuse in benchmark loop."""
        device = group_A[0].device
        group_A_col = []
        group_B_col = []
        group_C_col = []
        group_D_col = []

        for A, B in zip(group_A, group_B):
            M, K = A.shape
            N, K_b = B.shape

            A_cutlass = A.contiguous()
            B_cutlass = column_major_empty((K, N), device=device, dtype=torch.bfloat16)
            B_cutlass.copy_(B.T)
            C_cutlass = column_major_empty((M, N), device=device, dtype=torch.bfloat16)
            D_cutlass = column_major_empty((M, N), device=device, dtype=torch.bfloat16)

            group_A_col.append(A_cutlass)
            group_B_col.append(B_cutlass)
            group_C_col.append(C_cutlass)
            group_D_col.append(D_cutlass)

        return group_A_col, group_B_col, group_C_col, group_D_col

    def cutlass_perf_fn(gemm_plan):
        """Run pre-created CUTLASS plan."""
        flush_l2_cache()  # Flush L2 before CUTLASS
        gemm_plan.run()

    def prepare_deepgemm_data(block_A, block_B, block_C, group_m, N, K):
        """View the shared buffers in DeepGEMM contiguous grouped layout."""
        group_m = [int(m) for m in group_m]
        group_size = len(group_m)
        total_M = sum(group_m)
        alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
        assert all(m % alignment == 0 for m in group_m), (
            f"DeepGEMM requires every group M to be aligned to {alignment}: {group_m}"
        )

        a = block_A.view(total_M, K)
        b = block_B.view(group_size, N, K)
        d = block_C.view(total_M, N)
        grouped_layout = torch.cat([
            torch.full((m,), group_idx, device=DEVICE, dtype=torch.int32)
            for group_idx, m in enumerate(group_m)
        ]).contiguous()
        return a, b, d, grouped_layout

    def deepgemm_perf_fn(a, b, d, grouped_layout):
        flush_l2_cache()
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            a, b, d, grouped_layout, use_psum_layout=False
        )

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=['N'],
            x_vals=[2**i for i in range(7, 14)],
            line_arg='provider',
            line_vals=benchmark_line_vals,
            line_names=benchmark_line_names,
            styles=benchmark_styles,
            ylabel="runtime(ms)",
            plot_name="group-gemm-tma-wgmma-performance",
            args={},
        ))
    def benchmark_square_matrices(N, provider):
        group_size = 4
        # Allocate contiguous memory blocks
        total_A = group_size * N * N
        total_B = group_size * N * N
        total_C = group_size * N * N
        block_A = torch.rand(total_A, device=DEVICE, dtype=torch_dtype)
        block_B = torch.rand(total_B, device=DEVICE, dtype=torch_dtype)
        block_C = torch.empty(total_C, device=DEVICE, dtype=torch_dtype)

        group_A = []
        group_B_T = []
        g_sizes = []
        g_lds = []
        g_offsets = []
        group_C = []
        for i in range(group_size):
            offset = i * N * N
            A = block_A[offset : offset + N * N].view(N, N)
            B_T = block_B[offset : offset + N * N].view(N, N)
            C = block_C[offset : offset + N * N].view(N, N)
            group_A.append(A)
            group_B_T.append(B_T)
            group_C.append(C)
            g_sizes += [N, N, N]
            g_lds += [A.stride(0), B_T.stride(0), C.stride(0)]
            g_offsets += [offset, offset, offset]

        
        m_prefix = [0]
        for i in range(group_size):
            m_prefix.append(m_prefix[-1] + g_sizes[i * 3])
        d_g_m_prefix = torch.tensor(m_prefix, dtype=torch.int32, device=DEVICE)

        quantiles = [0.5, 0.2, 0.8]
        if provider == 'cublas':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: torch_perf_fn(group_A, group_B_T), quantiles=quantiles)
        if provider == 'deepgemm':
            dg_a, dg_b, dg_d, dg_layout = prepare_deepgemm_data(
                block_A, block_B, block_C, [N] * group_size, N, N)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: deepgemm_perf_fn(dg_a, dg_b, dg_d, dg_layout),
                quantiles=quantiles)
        if provider == 'cutlass':
            # Prepare CUTLASS data once, outside benchmark loop
            group_A_col, group_B_col, group_C_col, group_D_col = prepare_cutlass_data(group_A, group_B_T)
            gemm_plan = GroupedGemmBF16(group_A_col, group_B_col, group_C_col, group_D_col,
                                    alpha=1.0, beta=0.0)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: cutlass_perf_fn(gemm_plan), quantiles=quantiles)
            gemm_plan.close()
        if provider == 'triton-tma':
            a_desc, b_desc, c_desc = make_tma_descs(
                block_A, block_B, block_C, group_size * N, group_size * N, N, N)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: triton_tma_perf_fn(a_desc, b_desc, c_desc, d_g_m_prefix, group_size,
                                           N, N), quantiles=quantiles)
        if provider == 'triton-tma-wgmma':
            a_desc, b_desc, c_desc = make_abc_descs(
                block_A, block_B, block_C, group_size * N, group_size * N, N, N)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: triton_tma_wgmma_perf_fn(a_desc, b_desc, c_desc, d_g_m_prefix, group_size,
                                                 N, N), quantiles=quantiles)
        return ms, max_ms, min_ms

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=['M'],
            x_vals=[2**i for i in range(7, 14)],
            line_arg='provider',
            line_vals=benchmark_line_vals,
            line_names=benchmark_line_names,
            styles=benchmark_styles,
            ylabel="runtime(ms)",
            plot_name="group-gemm-tma-wgmma-performance-m-8192-k-8192",
            args={},
        ))
    def benchmark_batches(M, provider):
        N = 8192
        K = 8192
        group_size = 4
        # Allocate contiguous memory blocks
        total_A = group_size * M * K
        total_B = group_size * N * K
        total_C = group_size * M * N
        block_A = torch.rand(total_A, device=DEVICE, dtype=torch_dtype)
        block_B = torch.rand(total_B, device=DEVICE, dtype=torch_dtype)
        block_C = torch.empty(total_C, device=DEVICE, dtype=torch_dtype)

        group_A = []
        group_B_T = []
        g_sizes = []
        g_lds = []
        g_offsets = []
        group_C = []
        offset_A = 0
        offset_B = 0
        offset_C = 0
        for i in range(group_size):
            A = block_A[offset_A : offset_A + M * K].view(M, K)
            B_T = block_B[offset_B : offset_B + N * K].view(N, K)
            C = block_C[offset_C : offset_C + M * N].view(M, N)
            group_A.append(A)
            group_B_T.append(B_T)
            group_C.append(C)
            g_sizes += [M, N, K]
            g_lds += [A.stride(0), B_T.stride(0), C.stride(0)]
            g_offsets += [offset_A, offset_B, offset_C]
            offset_A += M * K
            offset_B += N * K
            offset_C += M * N


        m_prefix = [0]
        for i in range(group_size):
            m_prefix.append(m_prefix[-1] + g_sizes[i * 3])
        d_g_m_prefix = torch.tensor(m_prefix, dtype=torch.int32, device=DEVICE)

        quantiles = [0.5, 0.2, 0.8]
        if provider == 'cublas':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: torch_perf_fn(group_A, group_B_T), quantiles=quantiles)
        if provider == 'deepgemm':
            dg_a, dg_b, dg_d, dg_layout = prepare_deepgemm_data(
                block_A, block_B, block_C, [M] * group_size, N, K)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: deepgemm_perf_fn(dg_a, dg_b, dg_d, dg_layout),
                quantiles=quantiles)
        if provider == 'cutlass':
            # Prepare CUTLASS data once, outside benchmark loop
            group_A_col, group_B_col, group_C_col, group_D_col = prepare_cutlass_data(group_A, group_B_T)
            gemm_plan = GroupedGemmBF16(group_A_col, group_B_col, group_C_col, group_D_col,
                                    alpha=1.0, beta=0.0)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: cutlass_perf_fn(gemm_plan), quantiles=quantiles)
            gemm_plan.close()
        if provider == 'triton-tma':
            a_desc, b_desc, c_desc = make_tma_descs(
                block_A, block_B, block_C, group_size * M, group_size * N, N, K)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: triton_tma_perf_fn(a_desc, b_desc, c_desc, d_g_m_prefix, group_size,
                                           N, K), quantiles=quantiles)
        if provider == 'triton-tma-wgmma':
            a_desc, b_desc, c_desc = make_abc_descs(
                block_A, block_B, block_C, group_size * M, group_size * N, N, K)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: triton_tma_wgmma_perf_fn(a_desc, b_desc, c_desc, d_g_m_prefix, group_size,
                                                 N, K), quantiles=quantiles)

        return ms, max_ms, min_ms

    # Pre-generate one unbalanced per-expert M list per test point. Each x point
    # is an 8-tuple (m0..m7); Triton unpacks it into the 8 x_names, so the
    # benchmark table shows one column per expert with its actual M value.
    # DeepGEMM contiguous grouped GEMM uses (8, 4096) as one of its configs.
    UNBAL_GROUP_SIZE = 8

    def _gen_unbalanced_m(avg_M, group_size=UNBAL_GROUP_SIZE, seed=42):
        # DeepGEMM-style: each expert's M is the expected value jittered by a
        # uniform [0.7, 1.3] factor (see DeepGEMM generators.py), then aligned.
        import random
        random.seed(seed)
        ms = [int(avg_M * random.uniform(0.7, 1.3)) for _ in range(group_size)]
        ms = [max(128, (m // 128) * 128) for m in ms]   # align to 128
        return tuple(ms)

    unbalanced_m_vals = [_gen_unbalanced_m(2**i) for i in range(7, 14)]

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=['m0', 'm1', 'm2', 'm3', 'm4', 'm5', 'm6', 'm7'],
            x_vals=unbalanced_m_vals,
            line_arg='provider',
            line_vals=benchmark_line_vals,
            line_names=benchmark_line_names,
            styles=benchmark_styles,
            ylabel="runtime(ms)",
            plot_name="group-gemm-unbalanced-m-8192-k-8192",
            args={},
        ))
    def benchmark_unbalanced_m(m0, m1, m2, m3, m4, m5, m6, m7, provider):
        """
        Benchmark with unbalanced M distribution across experts.
        Simulates real MoE scenarios where different experts receive different
        token counts. Each expert's M is a separate column (m0..m7).
        """
        N = 8192
        K = 8192
        import numpy as np

        group_m = np.array([m0, m1, m2, m3, m4, m5, m6, m7], dtype=np.int64)
        group_size = len(group_m)

        # Record the actual per-expert M values for this test point
        print(f"\n  [Unbalanced M distribution: {group_m.tolist()}]")
        print(f"    Sum/Min/Max/Std: {group_m.sum()}/{group_m.min()}/{group_m.max()}/{group_m.std():.1f}")
        print(f"    Imbalance ratio (max/min): {group_m.max()/max(group_m.min(), 1):.2f}x")

        # Allocate contiguous memory blocks
        total_A = sum(group_m[i] * K for i in range(group_size))
        total_B = group_size * N * K
        total_C = sum(group_m[i] * N for i in range(group_size))

        block_A = torch.rand(total_A, device=DEVICE, dtype=torch_dtype)
        block_B = torch.rand(total_B, device=DEVICE, dtype=torch_dtype)
        block_C = torch.empty(total_C, device=DEVICE, dtype=torch_dtype)

        group_A = []
        group_B_T = []
        g_sizes = []
        group_C = []
        offset_A = 0
        offset_B = 0
        offset_C = 0

        for i in range(group_size):
            M = int(group_m[i])
            A = block_A[offset_A : offset_A + M * K].view(M, K)
            B_T = block_B[offset_B : offset_B + N * K].view(N, K)
            C = block_C[offset_C : offset_C + M * N].view(M, N)
            group_A.append(A)
            group_B_T.append(B_T)
            group_C.append(C)
            g_sizes += [M, N, K]
            offset_A += M * K
            offset_B += N * K
            offset_C += M * N

        # Build M prefix sum for grouped kernels
        m_prefix = [0]
        for i in range(group_size):
            m_prefix.append(m_prefix[-1] + g_sizes[i * 3])
        d_g_m_prefix = torch.tensor(m_prefix, dtype=torch.int32, device=DEVICE)

        total_M = m_prefix[-1]
        total_N = group_size * N

        quantiles = [0.5, 0.2, 0.8]
        if provider == 'cublas':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: torch_perf_fn(group_A, group_B_T), quantiles=quantiles)
        if provider == 'deepgemm':
            dg_a, dg_b, dg_d, dg_layout = prepare_deepgemm_data(
                block_A, block_B, block_C, group_m.tolist(), N, K)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: deepgemm_perf_fn(dg_a, dg_b, dg_d, dg_layout),
                quantiles=quantiles)
        if provider == 'cutlass':
            # Prepare CUTLASS data once, outside benchmark loop
            group_A_col, group_B_col, group_C_col, group_D_col = prepare_cutlass_data(group_A, group_B_T)
            gemm_plan = GroupedGemmBF16(group_A_col, group_B_col, group_C_col, group_D_col,
                                    alpha=1.0, beta=0.0)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: cutlass_perf_fn(gemm_plan), quantiles=quantiles)
            gemm_plan.close()
        if provider == 'triton-tma':
            a_desc, b_desc, c_desc = make_tma_descs(
                block_A, block_B, block_C, total_M, total_N, N, K)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: triton_tma_perf_fn(a_desc, b_desc, c_desc, d_g_m_prefix, group_size,
                                           N, K), quantiles=quantiles)
        if provider == 'triton-tma-wgmma':
            a_desc, b_desc, c_desc = make_abc_descs(
                block_A, block_B, block_C, total_M, total_N, N, K)
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: triton_tma_wgmma_perf_fn(a_desc, b_desc, c_desc, d_g_m_prefix, group_size,
                                                 N, K), quantiles=quantiles)

        # Calculate and print TFLOPS
        total_flops = sum(2 * group_m[i] * N * K for i in range(group_size))
        tflops = total_flops / (ms * 1e9)
        print(f"    {provider:20s}: {ms:6.3f} ms, {tflops:6.2f} TFLOPS")

        return ms, max_ms, min_ms

    print("\n[Benchmark] Square matrices (N x N x N):")
    benchmark_square_matrices.run(show_plots=True, print_data=True)
    print("\n[Benchmark] Batches (M x 8192 x 8192):")
    benchmark_batches.run(show_plots=True, print_data=True)
    print("\n[Benchmark] Unbalanced M distribution (simulating real MoE routing):")
    benchmark_unbalanced_m.run(show_plots=True, print_data=True)
