// RUN: triton-opt %s --allocate-shared-memory-nv='compute-capability=80 ptx-version=81' --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=81' -reconcile-unrealized-casts | FileCheck %s

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#row = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @unsupported_target_fallback
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.store
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.return
  tt.func @unsupported_target_fallback(%src: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #row, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    tle.extract_tile_store %src[%c0] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<64x32xf16, #row, #smem, mutable>
    tt.return
  }
}
