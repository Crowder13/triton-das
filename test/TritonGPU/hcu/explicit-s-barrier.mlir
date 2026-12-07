// RUN: triton-opt %s -triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' -tritonhcu-disable-ebarrier | FileCheck %s
// The pass option retains native s_barrier operations at whole-CTA scope.
// CHECK-LABEL: llvm.func @explicit_barrier
// CHECK-COUNT-2: rocdl.s.barrier
// CHECK-NOT: ttg.warp_specialize
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 64 : i32,
                   "ttg.total-num-warps" = 8 : i32,
                   ttg.target = "hip:gfx946"} {
  llvm.func @explicit_barrier() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.s.barrier
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}
