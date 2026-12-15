// Modified by Hygon Information Technology Co., Ltd., 2026.
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=arch=gfx942 | FileCheck %s --check-prefixes=CHECK,CDNA
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=arch=gfx950 | FileCheck %s --check-prefixes=CHECK,CDNA
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=arch=gfx936 | FileCheck %s --check-prefixes=CHECK,HCU
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=arch=gfx938 | FileCheck %s --check-prefixes=CHECK,HCU

// HCU (gfx936/gfx938) supports only .ca/.cg/.cs:
//   .cg load       -> 2   (SLC-only: L1 keeps HIT_LRU, only L2 is STREAM)
//   .cs load/store -> 3   (SC0|NT, same as upstream)
//   .cv/.wt/.wb    -> 0   (not supported yet: default policy)
// Other CDNA3/CDNA4 targets keep the upstream mapping.

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_cg
  tt.func @buffer_load_cg(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
    // HCU: %[[aux:.*]] = llvm.mlir.constant(2 : i32) : i32
    // CDNA: %[[aux:.*]] = llvm.mlir.constant(3 : i32) : i32
    // HCU: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, %[[aux]]
    // CDNA: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, %[[aux]]
    %ret = amdg.buffer_load %arg0[%offset] cacheModifier = cg : tensor<128xf32, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_cs
  tt.func @buffer_load_cs(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
    // CHECK: %[[aux:.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, %[[aux]]
    %ret = amdg.buffer_load %arg0[%offset] cacheModifier = cs : tensor<128xf32, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_cv
  tt.func @buffer_load_cv(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
    // CDNA: %[[aux:.*]] = llvm.mlir.constant(17 : i32) : i32
    // CDNA: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, %[[aux]]
    // HCU-NOT: llvm.mlir.constant(17 : i32)
    // HCU: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, %{{.*}} : f32
    %ret = amdg.buffer_load %arg0[%offset] cacheModifier = cv : tensor<128xf32, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_store_cs
  tt.func @buffer_store_cs(%value : tensor<128xf32, #blocked0>, %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
    // CHECK: %[[aux:.*]] = llvm.mlir.constant(3 : i32) : i32
    // CHECK: rocdl.raw.ptr.buffer.store {{.*}}, {{.*}}, {{.*}}, {{.*}}, %[[aux]]
    %c256_i32 = arith.constant 256 : i32
    amdg.buffer_store %value, %arg0[%offset] cacheModifier = cs stride = %c256_i32 : tensor<128xf32, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_store_wt
  tt.func @buffer_store_wt(%value : tensor<128xf32, #blocked0>, %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
    // CDNA: %[[aux:.*]] = llvm.mlir.constant(17 : i32) : i32
    // CDNA: rocdl.raw.ptr.buffer.store {{.*}}, {{.*}}, {{.*}}, {{.*}}, %[[aux]]
    // HCU-NOT: llvm.mlir.constant(17 : i32)
    // HCU: rocdl.raw.ptr.buffer.store {{.*}}, {{.*}}, {{.*}}, {{.*}}, %{{.*}} : f32
    %c256_i32 = arith.constant 256 : i32
    amdg.buffer_store %value, %arg0[%offset] cacheModifier = wt stride = %c256_i32 : tensor<128xf32, #blocked0>
    tt.return
  }
}
