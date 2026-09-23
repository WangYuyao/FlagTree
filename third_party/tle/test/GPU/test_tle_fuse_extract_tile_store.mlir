// Copyright 2025-     FlagOS Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

// RUN: triton-opt %s -split-input-file --triton-tle-fuse-extract-tile-store | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @fuse_inside_explicit_loop
  // CHECK-NOT: ttg.convert_layout
  // CHECK-NOT: tle.extract_tile
  // CHECK-NOT: scf.for
  // CHECK-DAG: %[[IDX0:.+]] = arith.constant 0 : i32
  // CHECK-DAG: %[[IDX1:.+]] = arith.constant 1 : i32
  // CHECK-DAG: %[[IDX2:.+]] = arith.constant 2 : i32
  // CHECK-DAG: %[[IDX3:.+]] = arith.constant 3 : i32
  // CHECK-DAG: %[[IDX4:.+]] = arith.constant 4 : i32
  // CHECK-DAG: %[[IDX5:.+]] = arith.constant 5 : i32
  // CHECK-DAG: %[[IDX6:.+]] = arith.constant 6 : i32
  // CHECK-DAG: %[[IDX7:.+]] = arith.constant 7 : i32
  // CHECK: tle.extract_tile_store %arg0[%[[IDX0]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX1]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX2]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX3]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX4]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX5]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX6]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[IDX7]]] into %arg1
  // CHECK-NOT: tle.extract_tile_store
  // CHECK-NOT: scf.for
  // CHECK-NOT: ttg.local_store
  tt.func @fuse_inside_explicit_loop(
      %mma_value: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %blocked_value = ttg.convert_layout %mma_value : tensor<64x256xf16, #mma> -> tensor<64x256xf16, #blocked>
    scf.for %index = %c0 to %c8 step %c1 : i32 {
      %tile = tle.extract_tile %blocked_value[%index] {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #blocked>, i32 -> tensor<64x32xf16, #blocked>
      ttg.local_store %tile, %dst : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // f32 cannot use the current 16-bit stmatrix path, so retain the original
  // chain even though it otherwise satisfies the structural fusion match.
  // CHECK-LABEL: tt.func @keep_unsupported_element
  // CHECK: ttg.convert_layout
  // CHECK: tle.extract_tile
  // CHECK: ttg.local_store
  // CHECK-NOT: tle.extract_tile_store
  tt.func @keep_unsupported_element(
      %mma_value: tensor<64x256xf32, #mma>,
      %dst: !ttg.memdesc<64x32xf32, #shared, #smem, mutable>) {
    %index = arith.constant 0 : i32
    %blocked_value = ttg.convert_layout %mma_value : tensor<64x256xf32, #mma> -> tensor<64x256xf32, #blocked>
    %tile = tle.extract_tile %blocked_value[%index] {tile_shape = array<i64: 64, 32>} : tensor<64x256xf32, #blocked>, i32 -> tensor<64x32xf32, #blocked>
    ttg.local_store %tile, %dst : tensor<64x32xf32, #blocked> -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // The target has no stmatrix support, so the fusion pass is a no-op.
  // CHECK-LABEL: tt.func @keep_unsupported_target
  // CHECK: ttg.convert_layout
  // CHECK: tle.extract_tile
  // CHECK: ttg.local_store
  // CHECK-NOT: tle.extract_tile_store
  tt.func @keep_unsupported_target(
      %mma_value: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #shared, #smem, mutable>) {
    %index = arith.constant 0 : i32
    %blocked_value = ttg.convert_layout %mma_value : tensor<64x256xf16, #mma> -> tensor<64x256xf16, #blocked>
    %tile = tle.extract_tile %blocked_value[%index] {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #blocked>, i32 -> tensor<64x32xf16, #blocked>
    ttg.local_store %tile, %dst : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // A full-tensor conversion with another user is deliberately left alone:
  // deleting it would not remove its shared-memory relay.
  // CHECK-LABEL: tt.func @keep_multi_use_conversion
  // CHECK: %[[BLOCKED:.+]] = ttg.convert_layout
  // CHECK: tle.extract_tile %[[BLOCKED]]
  // CHECK: ttg.local_store
  // CHECK-NOT: tle.extract_tile_store
  tt.func @keep_multi_use_conversion(
      %mma_value: tensor<64x256xf16, #mma>,
      %tile_dst: !ttg.memdesc<64x32xf16, #shared, #smem, mutable>,
      %full_dst: !ttg.memdesc<64x256xf16, #shared, #smem, mutable>,
      %index: i32) {
    %blocked_value = ttg.convert_layout %mma_value : tensor<64x256xf16, #mma> -> tensor<64x256xf16, #blocked>
    %tile = tle.extract_tile %blocked_value[%index] {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #blocked>, i32 -> tensor<64x32xf16, #blocked>
    ttg.local_store %tile, %tile_dst : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttg.local_store %blocked_value, %full_dst : tensor<64x256xf16, #blocked> -> !ttg.memdesc<64x256xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @keep_dynamic_loop
  // CHECK: ttg.convert_layout
  // CHECK: scf.for
  // CHECK: tle.extract_tile
  // CHECK: ttg.local_store
  // CHECK-NOT: tle.extract_tile_store
  tt.func @keep_dynamic_loop(
      %limit: i32, %mma_value: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 1 : i32
    %blocked_value = ttg.convert_layout %mma_value : tensor<64x256xf16, #mma> -> tensor<64x256xf16, #blocked>
    scf.for %index = %c0 to %limit step %c1 : i32 {
      %tile = tle.extract_tile %blocked_value[%index] {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #blocked>, i32 -> tensor<64x32xf16, #blocked>
      ttg.local_store %tile, %dst : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    }
    tt.return
  }
}


// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tt.func @unroll_nonunit_step
  // CHECK-NOT: scf.for
  // CHECK-DAG: %[[STEP1:.+]] = arith.constant 1 : i32
  // CHECK-DAG: %[[STEP3:.+]] = arith.constant 3 : i32
  // CHECK-DAG: %[[STEP5:.+]] = arith.constant 5 : i32
  // CHECK-DAG: %[[STEP7:.+]] = arith.constant 7 : i32
  // CHECK: tle.extract_tile_store %arg0[%[[STEP1]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[STEP3]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[STEP5]]] into %arg1
  // CHECK: tle.extract_tile_store %arg0[%[[STEP7]]] into %arg1
  tt.func @unroll_nonunit_step(
      %mma_value: tensor<64x256xf16, #mma>,
      %dst: !ttg.memdesc<64x32xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c1 = arith.constant 2 : i32
    %blocked_value = ttg.convert_layout %mma_value : tensor<64x256xf16, #mma> -> tensor<64x256xf16, #blocked>
    scf.for %index = %c0 to %c8 step %c1 : i32 {
      %tile = tle.extract_tile %blocked_value[%index] {tile_shape = array<i64: 64, 32>} : tensor<64x256xf16, #blocked>, i32 -> tensor<64x32xf16, #blocked>
      ttg.local_store %tile, %dst : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    }
    tt.return
  }
}
