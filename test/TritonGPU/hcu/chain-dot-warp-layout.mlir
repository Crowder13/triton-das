// RUN: triton-opt %s --split-input-file --tritonhcu-accelerate-matmul="arch-generation-name=gfx946" | FileCheck %s
// RUN: triton-opt %s --split-input-file --tritonhcu-accelerate-matmul="arch-generation-name=gfx938" | FileCheck %s

// Reduced head -> tail-A chains distribute only surplus M warps to N.
// CHECK-DAG: #[[$HEAD_small_m:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-DAG: #[[$TAIL_small_m:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-LABEL: tt.func public @small_m
// CHECK: tt.dot {{.*}} -> tensor<16x64xf32, #[[$HEAD_small_m]]>
// CHECK: tt.dot {{.*}} -> tensor<16x128xf32, #[[$TAIL_small_m]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  tt.func public @small_m(%q: tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>, %k: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>, %v: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>) -> tensor<16x128xf32, #blocked> {
    %zero = arith.constant dense<0.0> : tensor<16x64xf32, #blocked>
    %score = tt.dot %q, %k, %zero : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<16x64xf32, #blocked>
    %sum = "tt.reduce"(%score) ({
    ^bb0(%x: f32, %y: f32):
      %z = arith.addf %x, %y : f32
      tt.reduce.return %z : f32
    }) {axis = 1 : i32} : (tensor<16x64xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %expand = tt.expand_dims %sum {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
    %broadcast = tt.broadcast %expand : tensor<16x1xf32, #blocked> -> tensor<16x64xf32, #blocked>
    %p = arith.divf %score, %broadcast : tensor<16x64xf32, #blocked>
    %half = arith.truncf %p : tensor<16x64xf32, #blocked> to tensor<16x64xbf16, #blocked>
    %pa = ttg.convert_layout %half : tensor<16x64xbf16, #blocked> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>
    %acc = arith.constant dense<0.0> : tensor<16x128xf32, #blocked>
    %result = tt.dot %pa, %v, %acc : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<16x128xf32, #blocked>
    tt.return %result : tensor<16x128xf32, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$HEAD_full_m:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [4, 1]{{.*}}>
// CHECK-LABEL: tt.func public @full_m
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$HEAD_full_m]]>
// CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[$HEAD_full_m]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  tt.func public @full_m(%q: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>, %k: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>, %v: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>) -> tensor<64x128xf32, #blocked> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32, #blocked>
    %score = tt.dot %q, %k, %zero : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<64x64xf32, #blocked>
    %sum = "tt.reduce"(%score) ({
    ^bb0(%x: f32, %y: f32):
      %z = arith.addf %x, %y : f32
      tt.reduce.return %z : f32
    }) {axis = 1 : i32} : (tensor<64x64xf32, #blocked>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %expand = tt.expand_dims %sum {axis = 1 : i32} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xf32, #blocked>
    %broadcast = tt.broadcast %expand : tensor<64x1xf32, #blocked> -> tensor<64x64xf32, #blocked>
    %p = arith.divf %score, %broadcast : tensor<64x64xf32, #blocked>
    %half = arith.truncf %p : tensor<64x64xf32, #blocked> to tensor<64x64xbf16, #blocked>
    %pa = ttg.convert_layout %half : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>
    %acc = arith.constant dense<0.0> : tensor<64x128xf32, #blocked>
    %result = tt.dot %pa, %v, %acc : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<64x128xf32, #blocked>
    tt.return %result : tensor<64x128xf32, #blocked>
  }
}

// -----

// CHECK-DAG: #[[$HEAD_narrow_tail:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [1, 4]{{.*}}>
// CHECK-DAG: #[[$TAIL_narrow_tail:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [4, 1]{{.*}}>
// CHECK-LABEL: tt.func public @narrow_tail
// CHECK: tt.dot {{.*}} -> tensor<16x64xf32, #[[$HEAD_narrow_tail]]>
// CHECK: tt.dot {{.*}} -> tensor<16x16xf32, #[[$TAIL_narrow_tail]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  tt.func public @narrow_tail(%q: tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>, %k: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>, %v: tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>) -> tensor<16x16xf32, #blocked> {
    %zero = arith.constant dense<0.0> : tensor<16x64xf32, #blocked>
    %score = tt.dot %q, %k, %zero : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<16x64xf32, #blocked>
    %sum = "tt.reduce"(%score) ({
    ^bb0(%x: f32, %y: f32):
      %z = arith.addf %x, %y : f32
      tt.reduce.return %z : f32
    }) {axis = 1 : i32} : (tensor<16x64xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %expand = tt.expand_dims %sum {axis = 1 : i32} : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xf32, #blocked>
    %broadcast = tt.broadcast %expand : tensor<16x1xf32, #blocked> -> tensor<16x64xf32, #blocked>
    %p = arith.divf %score, %broadcast : tensor<16x64xf32, #blocked>
    %half = arith.truncf %p : tensor<16x64xf32, #blocked> to tensor<16x64xbf16, #blocked>
    %pa = ttg.convert_layout %half : tensor<16x64xbf16, #blocked> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>
    %acc = arith.constant dense<0.0> : tensor<16x16xf32, #blocked>
    %result = tt.dot %pa, %v, %acc : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<16x16xf32, #blocked>
    tt.return %result : tensor<16x16xf32, #blocked>
  }
}

// -----

// CHECK: #[[$MMA_keep_complete_panels:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 2]{{.*}}tilesPerWarp = [1, 2]{{.*}}>
// CHECK-LABEL: tt.func public @keep_complete_panels
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #[[$MMA_keep_complete_panels]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  tt.func public @keep_complete_panels(%a: tensor<64x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>, %b: tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>) -> tensor<64x64xf32, #blocked> {
    %c = arith.constant dense<0.0> : tensor<64x64xf32, #blocked>
    %r = tt.dot %a, %b, %c : tensor<64x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<64x64xf32, #blocked>
    tt.return %r : tensor<64x64xf32, #blocked>
  }
}

// -----

// CHECK: #[[$MMA_restore_narrow_panel:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [4, 2]{{.*}}mmacLayout = 2}>
// CHECK-LABEL: tt.func public @restore_narrow_panel
// CHECK: tt.dot {{.*}} -> tensor<64x32xf32, #[[$MMA_restore_narrow_panel]]>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  tt.func public @restore_narrow_panel(%a: tensor<64x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>>, %b: tensor<32x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>>) -> tensor<64x32xf32, #blocked> {
    %c = arith.constant dense<0.0> : tensor<64x32xf32, #blocked>
    %r = tt.dot %a, %b, %c : tensor<64x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 0}>> * tensor<32x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 0}>> -> tensor<64x32xf32, #blocked>
    tt.return %r : tensor<64x32xf32, #blocked>
  }
}

// -----

// Surplus M warps use ordinary tiles rather than doubling replicated MMACs.
// CHECK: #[[$FLAT_f16:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 2]{{.*}}mmacLayout = 2}>
// CHECK-LABEL: tt.func public @flat_surplus_m_f16
// CHECK: tt.dot {{.*}} -> tensor<16x32xf32, #[[$FLAT_f16]]>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_b = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_c = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @flat_surplus_m_f16(%a: tensor<16x64xf16, #blocked_a>, %B: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %stride_b0: i32 {tt.divisibility = 16 : i32}) -> tensor<16x32xf32, #blocked_c> {
    %offs_m = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>>
    %offs_n = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>>
    %rm = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>> -> tensor<64x1xi32, #blocked_b>
    %rn = tt.expand_dims %offs_n {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>> -> tensor<1x32xi32, #blocked_b>
    %sm = tt.splat %stride_b0 : i32 -> tensor<64x1xi32, #blocked_b>
    %m0 = arith.muli %rm, %sm : tensor<64x1xi32, #blocked_b>
    %bfull = tt.splat %B : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #blocked_b>
    %m0b = tt.broadcast %m0 : tensor<64x1xi32, #blocked_b> -> tensor<64x32xi32, #blocked_b>
    %rn2 = tt.broadcast %rn : tensor<1x32xi32, #blocked_b> -> tensor<64x32xi32, #blocked_b>
    %boff = arith.addi %m0b, %rn2 : tensor<64x32xi32, #blocked_b>
    %bptr = tt.addptr %bfull, %boff : tensor<64x32x!tt.ptr<f16>, #blocked_b>, tensor<64x32xi32, #blocked_b>
    %b = tt.load %bptr : tensor<64x32x!tt.ptr<f16>, #blocked_b>
    %c = arith.constant dense<0.0> : tensor<16x32xf32, #blocked_c>
    %av = ttg.convert_layout %a : tensor<16x64xf16, #blocked_a> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>>
    %bv = ttg.convert_layout %b : tensor<64x32xf16, #blocked_b> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>>
    %d = tt.dot %av, %bv, %c : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>> * tensor<64x32xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>> -> tensor<16x32xf32, #blocked_c>
    tt.return %d : tensor<16x32xf32, #blocked_c>
  }
}

// -----

// Surplus M warps use ordinary tiles rather than doubling replicated MMACs.
// CHECK: #[[$FLAT_i8:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 2]{{.*}}mmacLayout = 2}>
// CHECK-LABEL: tt.func public @flat_surplus_m_i8
// CHECK: tt.dot {{.*}} -> tensor<16x32xi32, #[[$FLAT_i8]]>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_b = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_c = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @flat_surplus_m_i8(%a: tensor<16x64xi8, #blocked_a>, %B: !tt.ptr<i8> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %stride_b0: i32 {tt.divisibility = 16 : i32}) -> tensor<16x32xi32, #blocked_c> {
    %offs_m = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>>
    %offs_n = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>>
    %rm = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>> -> tensor<64x1xi32, #blocked_b>
    %rn = tt.expand_dims %offs_n {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>> -> tensor<1x32xi32, #blocked_b>
    %sm = tt.splat %stride_b0 : i32 -> tensor<64x1xi32, #blocked_b>
    %m0 = arith.muli %rm, %sm : tensor<64x1xi32, #blocked_b>
    %bfull = tt.splat %B : !tt.ptr<i8> -> tensor<64x32x!tt.ptr<i8>, #blocked_b>
    %m0b = tt.broadcast %m0 : tensor<64x1xi32, #blocked_b> -> tensor<64x32xi32, #blocked_b>
    %rn2 = tt.broadcast %rn : tensor<1x32xi32, #blocked_b> -> tensor<64x32xi32, #blocked_b>
    %boff = arith.addi %m0b, %rn2 : tensor<64x32xi32, #blocked_b>
    %bptr = tt.addptr %bfull, %boff : tensor<64x32x!tt.ptr<i8>, #blocked_b>, tensor<64x32xi32, #blocked_b>
    %b = tt.load %bptr : tensor<64x32x!tt.ptr<i8>, #blocked_b>
    %c = arith.constant dense<0> : tensor<16x32xi32, #blocked_c>
    %av = ttg.convert_layout %a : tensor<16x64xi8, #blocked_a> -> tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>>
    %bv = ttg.convert_layout %b : tensor<64x32xi8, #blocked_b> -> tensor<64x32xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>>
    %d = tt.dot %av, %bv, %c : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>> * tensor<64x32xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>> -> tensor<16x32xi32, #blocked_c>
    tt.return %d : tensor<16x32xi32, #blocked_c>
  }
}

// -----

// Surplus M warps use ordinary tiles rather than doubling replicated MMACs.
// CHECK: #[[$FLAT_W8_f16:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 4]{{.*}}mmacLayout = 2}>
// CHECK-LABEL: tt.func public @flat_surplus_m_w8_f16
// CHECK: tt.dot {{.*}} -> tensor<16x64xf32, #[[$FLAT_W8_f16]]>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked_b = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked_c = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @flat_surplus_m_w8_f16(%a: tensor<16x64xf16, #blocked_a>, %B: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %stride_b0: i32 {tt.divisibility = 16 : i32}) -> tensor<16x64xf32, #blocked_c> {
    %offs_m = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>>
    %offs_n = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>>
    %rm = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>> -> tensor<64x1xi32, #blocked_b>
    %rn = tt.expand_dims %offs_n {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>> -> tensor<1x64xi32, #blocked_b>
    %sm = tt.splat %stride_b0 : i32 -> tensor<64x1xi32, #blocked_b>
    %m0 = arith.muli %rm, %sm : tensor<64x1xi32, #blocked_b>
    %bfull = tt.splat %B : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #blocked_b>
    %m0b = tt.broadcast %m0 : tensor<64x1xi32, #blocked_b> -> tensor<64x64xi32, #blocked_b>
    %rn2 = tt.broadcast %rn : tensor<1x64xi32, #blocked_b> -> tensor<64x64xi32, #blocked_b>
    %boff = arith.addi %m0b, %rn2 : tensor<64x64xi32, #blocked_b>
    %bptr = tt.addptr %bfull, %boff : tensor<64x64x!tt.ptr<f16>, #blocked_b>, tensor<64x64xi32, #blocked_b>
    %b = tt.load %bptr : tensor<64x64x!tt.ptr<f16>, #blocked_b>
    %c = arith.constant dense<0.0> : tensor<16x64xf32, #blocked_c>
    %av = ttg.convert_layout %a : tensor<16x64xf16, #blocked_a> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>>
    %bv = ttg.convert_layout %b : tensor<64x64xf16, #blocked_b> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>>
    %d = tt.dot %av, %bv, %c : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>> -> tensor<16x64xf32, #blocked_c>
    tt.return %d : tensor<16x64xf32, #blocked_c>
  }
}

// -----

// Surplus M warps use ordinary tiles rather than doubling replicated MMACs.
// CHECK: #[[$FLAT_W8_i8:[a-zA-Z0-9_]+]] = #ttg.amd_mfma<{{.*}}warpsPerCTA = [2, 4]{{.*}}mmacLayout = 2}>
// CHECK-LABEL: tt.func public @flat_surplus_m_w8_i8
// CHECK: tt.dot {{.*}} -> tensor<16x64xi32, #[[$FLAT_W8_i8]]>
#blocked_a = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked_b = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked_c = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @flat_surplus_m_w8_i8(%a: tensor<16x64xi8, #blocked_a>, %B: !tt.ptr<i8> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %stride_b0: i32 {tt.divisibility = 16 : i32}) -> tensor<16x64xi32, #blocked_c> {
    %offs_m = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>>
    %offs_n = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>>
    %rm = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked_b}>> -> tensor<64x1xi32, #blocked_b>
    %rn = tt.expand_dims %offs_n {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked_b}>> -> tensor<1x64xi32, #blocked_b>
    %sm = tt.splat %stride_b0 : i32 -> tensor<64x1xi32, #blocked_b>
    %m0 = arith.muli %rm, %sm : tensor<64x1xi32, #blocked_b>
    %bfull = tt.splat %B : !tt.ptr<i8> -> tensor<64x64x!tt.ptr<i8>, #blocked_b>
    %m0b = tt.broadcast %m0 : tensor<64x1xi32, #blocked_b> -> tensor<64x64xi32, #blocked_b>
    %rn2 = tt.broadcast %rn : tensor<1x64xi32, #blocked_b> -> tensor<64x64xi32, #blocked_b>
    %boff = arith.addi %m0b, %rn2 : tensor<64x64xi32, #blocked_b>
    %bptr = tt.addptr %bfull, %boff : tensor<64x64x!tt.ptr<i8>, #blocked_b>, tensor<64x64xi32, #blocked_b>
    %b = tt.load %bptr : tensor<64x64x!tt.ptr<i8>, #blocked_b>
    %c = arith.constant dense<0> : tensor<16x64xi32, #blocked_c>
    %av = ttg.convert_layout %a : tensor<16x64xi8, #blocked_a> -> tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>>
    %bv = ttg.convert_layout %b : tensor<64x64xi8, #blocked_b> -> tensor<64x64xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>>
    %d = tt.dot %av, %bv, %c : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked_c, kWidth = 0}>> * tensor<64x64xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked_c, kWidth = 0}>> -> tensor<16x64xi32, #blocked_c>
    tt.return %d : tensor<16x64xi32, #blocked_c>
  }
}
