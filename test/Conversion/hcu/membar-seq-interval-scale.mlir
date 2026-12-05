// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-hcu-to-llvm='arch=gfx946' | FileCheck %s --implicit-check-not=ttg.abarrier_seq_interval
// Compile-only dependency fixtures. The same suppression policy covers Scale
// publication barriers. Internal accesses are user-owned even after arrive.
// CHECK-LABEL: llvm.func @scale_owned_interval
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 64], isTransposed = false, mmacLayout = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, ttg.target = "hip:gfx946", "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @scale_owned_interval(%a: tensor<64x128xi8, #a>, %b: tensor<128x64xi8, #b>,
                    %c: tensor<64x64xf32, #mma>,
                    %srcA: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %srcB: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %out: tensor<64x64x!tt.ptr<f32>, #mma>) {
    %c0 = arith.constant 0 : i32
    rocdl.hcu.s.abarrier.seq %c0
    %sa = amdg.scale_write %srcA {mode = 2 : i32, row_base = 0 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory>
    %sb = amdg.scale_write %srcB {mode = 2 : i32, row_base = 32 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory>
    %d = amdg.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<64x128xi8, #a>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory> * tensor<128x64xi8, #b>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory> -> tensor<64x64xf32, #mma>
    %ready = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.store %out, %d : tensor<64x64x!tt.ptr<f32>, #mma>
    tt.return
  }
}


// -----

// CHECK-LABEL: llvm.func @scale_after_arrive
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 64], isTransposed = false, mmacLayout = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, ttg.target = "hip:gfx946", "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @scale_after_arrive(%a: tensor<64x128xi8, #a>, %b: tensor<128x64xi8, #b>,
                    %c: tensor<64x64xf32, #mma>,
                    %srcA: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %srcB: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %out: tensor<64x64x!tt.ptr<f32>, #mma>) {
    %c0 = arith.constant 0 : i32
    rocdl.hcu.s.abarrier.seq %c0
    %sa = amdg.scale_write %srcA {mode = 2 : i32, row_base = 0 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory>
    %sb = amdg.scale_write %srcB {mode = 2 : i32, row_base = 32 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory>
    %ready = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %d = amdg.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<64x128xi8, #a>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory> * tensor<128x64xi8, #b>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory> -> tensor<64x64xf32, #mma>
    tt.store %out, %d : tensor<64x64x!tt.ptr<f32>, #mma>
    tt.return
  }
}


// -----

// CHECK-LABEL: llvm.func @scale_explicit_barrier
// CHECK: rocdl.s.barrier
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 64], isTransposed = false, mmacLayout = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, ttg.target = "hip:gfx946", "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @scale_explicit_barrier(%a: tensor<64x128xi8, #a>, %b: tensor<128x64xi8, #b>,
                    %c: tensor<64x64xf32, #mma>,
                    %srcA: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %srcB: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %out: tensor<64x64x!tt.ptr<f32>, #mma>) {
    %c0 = arith.constant 0 : i32
    rocdl.hcu.s.abarrier.seq %c0
    %sa = amdg.scale_write %srcA {mode = 2 : i32, row_base = 0 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory>
    %sb = amdg.scale_write %srcB {mode = 2 : i32, row_base = 32 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory>
    ttg.barrier local
    %d = amdg.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<64x128xi8, #a>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory> * tensor<128x64xi8, #b>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory> -> tensor<64x64xf32, #mma>
    %ready = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.store %out, %d : tensor<64x64x!tt.ptr<f32>, #mma>
    tt.return
  }
}


// -----

// Writes outside the interval retain their normal publication dependency.
// CHECK-LABEL: llvm.func @scale_outside_history
// CHECK: rocdl.hcu.s.abarrier.arrive
// CHECK: rocdl.s.barrier
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 64], isTransposed = false, mmacLayout = 2}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, ttg.target = "hip:gfx946", "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @scale_outside_history(%a: tensor<64x128xi8, #a>, %b: tensor<128x64xi8, #b>,
                    %c: tensor<64x64xf32, #mma>,
                    %srcA: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %srcB: !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory>,
                    %out: tensor<64x64x!tt.ptr<f32>, #mma>) {
    %c0 = arith.constant 0 : i32
    %sa = amdg.scale_write %srcA {mode = 2 : i32, row_base = 0 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory>
    %sb = amdg.scale_write %srcB {mode = 2 : i32, row_base = 32 : i32} : !ttg.memdesc<64x8xi8, #shared, #ttg.shared_memory> -> !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory>
    rocdl.hcu.s.abarrier.seq %c0
    %ready = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %d = amdg.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<64x128xi8, #a>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory> * tensor<128x64xi8, #b>, !ttg.memdesc<64x8xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory> -> tensor<64x64xf32, #mma>
    tt.store %out, %d : tensor<64x64x!tt.ptr<f32>, #mma>
    tt.return
  }
}
