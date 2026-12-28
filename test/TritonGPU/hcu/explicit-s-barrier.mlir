// RUN: triton-opt %s --split-input-file -triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' -tritonhcu-disable-ebarrier | FileCheck %s
// RUN: triton-opt %s --split-input-file -triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=EB

// User-authored `hcu.s_barrier()` (unmarked `rocdl.s.barrier`) and
// `gl.thread_barrier()` / `tl.debug_barrier()` (unmarked `rocdl.barrier`)
// remain whole-CTA barriers in both abarrier and ebarrier modes.
// CHECK-LABEL: llvm.func @explicit_user_barriers
// CHECK-NOT: rocdl.hcu.s.abarrier.init
// CHECK: rocdl.s.barrier
// CHECK: rocdl.barrier
// CHECK: rocdl.s.barrier
// CHECK: rocdl.barrier
// CHECK-NOT: rocdl.hcu.s.abarrier
// CHECK-NOT: ttg.warp_specialize
// EB-LABEL: llvm.func @explicit_user_barriers
// EB-NOT: rocdl.hcu.s.ebarrier.sync {{.*}}, 4
// EB: rocdl.s.barrier
// EB-NEXT: rocdl.barrier
// EB: rocdl.s.barrier
// EB-NEXT: rocdl.barrier
// EB-NOT: rocdl.hcu.s.ebarrier.sync {{.*}}, 4
// EB-NOT: ttg.warp_specialize
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 64 : i32,
                   "ttg.total-num-warps" = 8 : i32,
                   ttg.target = "hip:gfx946"} {
  llvm.func @explicit_user_barriers() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.s.barrier
      rocdl.barrier
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier
      rocdl.barrier
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}

// -----

// Compiler-inserted barriers (`hcu.partition_barrier`) lower to partition-local
// abarriers (when ebarrier is disabled) or ebarriers (when ebarrier is enabled),
// while coexisting user-authored barriers stay whole-CTA in both modes.
// CHECK-LABEL: llvm.func @membar_and_user_barriers
// CHECK-COUNT-2: rocdl.hcu.s.abarrier.init
// CHECK: rocdl.s.barrier
// CHECK: rocdl.hcu.s.abarrier.try.wait
// CHECK: rocdl.s.barrier
// CHECK-COUNT-2: rocdl.hcu.s.abarrier.inv
// CHECK: rocdl.hcu.s.abarrier.try.wait
// CHECK: rocdl.barrier
// CHECK-NOT: ttg.warp_specialize
// EB-LABEL: llvm.func @membar_and_user_barriers
// EB: %[[M_EB6:.*]] = llvm.mlir.constant(6 : i32)
// EB-NEXT: rocdl.hcu.s.ebarrier.sync %[[M_EB6]], 4
// EB-NEXT: rocdl.s.barrier
// EB: %[[M_EB7:.*]] = llvm.mlir.constant(7 : i32)
// EB-NEXT: rocdl.hcu.s.ebarrier.sync %[[M_EB7]], 4
// EB-NEXT: rocdl.barrier
// EB-NOT: ttg.warp_specialize
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 64 : i32,
                   "ttg.total-num-warps" = 8 : i32,
                   ttg.target = "hip:gfx946"} {
  llvm.func @membar_and_user_barriers() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.barrier {hcu.partition_barrier}
      rocdl.s.barrier
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.barrier
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}
