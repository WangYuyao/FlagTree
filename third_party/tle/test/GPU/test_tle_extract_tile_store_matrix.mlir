// RUN: triton-opt %s --allocate-shared-memory-nv='compute-capability=90 ptx-version=81' --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=81' -reconcile-unrealized-casts | FileCheck %s
// Integration tests: require the previous extract_tile_store op/fusion patch.
// Check actual NVVM selection; the standalone C++ test checks tile values.

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#row = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#col = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#swizzle = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#bad = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 2, order = [1, 0]}>
#stages = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [2, 1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @static_nonzero
  // CHECK-NOT: llvm.store
  // CHECK: nvvm.stmatrix
  // CHECK-NOT: llvm.store
  // CHECK: llvm.return
  tt.func @static_nonzero(%src: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #row, #smem, mutable>) {
    %c3 = arith.constant 3 : i32
    tle.extract_tile_store %src[%c3] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<64x32xf16, #row, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: llvm.func @transpose_candidate
  // CHECK: nvvm.stmatrix {{.*}}layout = #nvvm.mma_layout<col>
  // CHECK-NOT: llvm.store
  // CHECK: llvm.return
  tt.func @transpose_candidate(%src: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #col, #smem, mutable>) {
    %c1 = arith.constant 1 : i32
    tle.extract_tile_store %src[%c1] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<64x32xf16, #col, #smem, mutable>
    tt.return
  }

  // A uniform dynamic index is accepted only after every possible tile
  // origin is proven to select registers without changing lane or warp.
  // CHECK-LABEL: llvm.func @uniform_dynamic_ring
  // CHECK: llvm.select
  // CHECK: nvvm.stmatrix
  // CHECK-NOT: llvm.store
  // CHECK: llvm.return
  tt.func @uniform_dynamic_ring(%src: tensor<64x256xf16, #mma>,
      %slots: !ttg.memdesc<4x64x32xf16, #stages, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %c8 = arith.constant 8 : i32
    scf.for %nn = %c0 to %c8 step %c1 : i32 {
      %slot = arith.remui %nn, %c4 : i32
      %dst = ttg.memdesc_index %slots[%slot] : !ttg.memdesc<4x64x32xf16, #stages, #smem, mutable> -> !ttg.memdesc<64x32xf16, #swizzle, #smem, mutable>
      tle.extract_tile_store %src[%nn] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<64x32xf16, #swizzle, #smem, mutable>
    }
    tt.return
  }

  // Unknown function argument uniformity: preserve the scalar fallback.
  // CHECK-LABEL: llvm.func @unknown_index
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.store
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.return
  tt.func @unknown_index(%src: tensor<64x256xf16, #mma>, %index: i32,
      %dst: !ttg.memdesc<64x32xf16, #row, #smem, mutable>) {
    tle.extract_tile_store %src[%index] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<64x32xf16, #row, #smem, mutable>
    tt.return
  }

  // This origin/shape cuts the MMA warp ownership period: reject it.
  // CHECK-LABEL: llvm.func @warp_slice_fallback
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.store
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.return
  tt.func @warp_slice_fallback(%src: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<16x32xf16, #row, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    tle.extract_tile_store %src[%c0] into %dst {tile_shape = array<i64: 16, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<16x32xf16, #row, #smem, mutable>
    tt.return
  }
  // Shape alone is insufficient: this fixed swizzle does not factor into an
  // stmatrix hardware tile and repeats, so it must use the scalar path.
  // CHECK-LABEL: llvm.func @layout_mismatch_fallback
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.store
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.return
  tt.func @layout_mismatch_fallback(%src: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #bad, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    tle.extract_tile_store %src[%c0] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #mma>, i32, !ttg.memdesc<64x32xf16, #bad, #smem, mutable>
    tt.return
  }

  // stmatrix selection is currently limited to 16-bit elements.
  // CHECK-LABEL: llvm.func @unsupported_element_fallback
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.store
  // CHECK-NOT: nvvm.stmatrix
  // CHECK: llvm.return
  tt.func @unsupported_element_fallback(%src: tensor<64x256xf32, #mma>,
      %dst: !ttg.memdesc<64x32xf32, #row, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    tle.extract_tile_store %src[%c0] into %dst {tile_shape = array<i64: 64, 32>} : tensor<64x256xf32, #mma>, i32, !ttg.memdesc<64x32xf32, #row, #smem, mutable>
    tt.return
  }

}
