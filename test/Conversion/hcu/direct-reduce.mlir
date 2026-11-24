// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-hcu-to-llvm="arch=gfx946" | FileCheck %s
// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-hcu-to-llvm="arch=gfx938" | FileCheck %s

// Four warp partials are published once; results stay in registers.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
// CHECK-LABEL: llvm.func @sum(
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.store {{.*}} : f32, !llvm.ptr<3>
// CHECK: rocdl.s.barrier
// CHECK-NOT: rocdl.s.barrier
// CHECK-NOT: llvm.store {{.*}}!llvm.ptr<3>
// CHECK: llvm.load {{.*}}!llvm.ptr<3> -> f32
// CHECK-NOT: rocdl.s.barrier
// CHECK-NOT: llvm.store {{.*}}!llvm.ptr<3>
// CHECK: llvm.return
  tt.func public @sum(%x: tensor<1024xf32, #blocked>, %out: !tt.ptr<f32>) {
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) {axis = 0 : i32} : (tensor<1024xf32, #blocked>) -> f32
    tt.store %out, %r : !tt.ptr<f32>
    tt.return
  }
}

// -----

// Value/index states must be combined together, including equal-value ties.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
// CHECK-LABEL: llvm.func @argmax(
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.store {{.*}} : f32, !llvm.ptr<3>
// CHECK: rocdl.s.barrier
// CHECK-NOT: rocdl.s.barrier
// CHECK-NOT: llvm.store {{.*}}!llvm.ptr<3>
// CHECK: llvm.load {{.*}}!llvm.ptr<3> -> f32
// CHECK: llvm.load {{.*}}!llvm.ptr<3> -> i32
// CHECK: llvm.select
// CHECK-NOT: rocdl.s.barrier
// CHECK-NOT: llvm.store {{.*}}!llvm.ptr<3>
// CHECK: llvm.return
  tt.func public @argmax(%x: tensor<1024xf32, #blocked>, %i: tensor<1024xi32, #blocked>, %out: !tt.ptr<f32>, %index_out: !tt.ptr<i32>) {
    %r:2 = "tt.reduce"(%x, %i) ({
    ^bb0(%a: f32, %ai: i32, %b: f32, %bi: i32):
      %gt = arith.cmpf ogt, %a, %b : f32
      %eq = arith.cmpf oeq, %a, %b : f32
      %lt = arith.cmpi slt, %ai, %bi : i32
      %tie = arith.andi %eq, %lt : i1
      %take = arith.ori %gt, %tie : i1
      %v = arith.select %take, %a, %b : f32
      %idx = arith.select %take, %ai, %bi : i32
      tt.reduce.return %v, %idx : f32, i32
    }) {axis = 0 : i32} : (tensor<1024xf32, #blocked>, tensor<1024xi32, #blocked>) -> (f32, i32)
    tt.store %out, %r#0 : !tt.ptr<f32>
    tt.store %index_out, %r#1 : !tt.ptr<i32>
    tt.return
  }
}

// -----

// Expensive tuple arithmetic retains the 3.9 generic layout-conversion path.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
// CHECK-LABEL: llvm.func @expensive_tuple(
// CHECK: rocdl.s.barrier
// CHECK: llvm.load {{.*}}!llvm.ptr<3> -> vector<1xf32>
// CHECK: llvm.store {{.*}} : vector<1xf32>, !llvm.ptr<3>
// CHECK: rocdl.s.barrier
// CHECK: llvm.load {{.*}}!llvm.ptr<3> -> vector<1xf32>
// CHECK: llvm.fmul
// CHECK-NOT: rocdl.s.barrier
// CHECK: llvm.return
  tt.func public @expensive_tuple(%x: tensor<1024xf32, #blocked>, %y: tensor<1024xf32, #blocked>, %out: !tt.ptr<f32>, %other: !tt.ptr<f32>) {
    %r:2 = "tt.reduce"(%x, %y) ({
    ^bb0(%a: f32, %b: f32, %c: f32, %d: f32):
      %v = arith.mulf %a, %c : f32
      %w = arith.addf %b, %d : f32
      tt.reduce.return %v, %w : f32, f32
    }) {axis = 0 : i32} : (tensor<1024xf32, #blocked>, tensor<1024xf32, #blocked>) -> (f32, f32)
    tt.store %out, %r#0 : !tt.ptr<f32>
    tt.store %other, %r#1 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// Tensor results load all four contiguous warp partials as one aligned vector.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 64], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  // CHECK-LABEL: llvm.func @tensor_sum(
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.load {{.*}}alignment = 16 : i64{{.*}} -> vector<4xf32>
  // CHECK-NOT: llvm.store {{.*}}!llvm.ptr<3>
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @tensor_sum(%x: tensor<4x1024xf32, #blocked>, %out: tensor<4x!tt.ptr<f32>, #slice>) {
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) {axis = 1 : i32} : (tensor<4x1024xf32, #blocked>) -> tensor<4xf32, #slice>
    tt.store %out, %r : tensor<4x!tt.ptr<f32>, #slice>
    tt.return
  }
}
