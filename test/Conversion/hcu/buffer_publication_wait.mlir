// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// RUN: triton-opt %s --allocate-shared-memory --convert-triton-hcu-to-llvm='arch=gfx936' | FileCheck %s

// On 3.9 the LDS drain of a ttg.barrier is expressed as an LLVM memory fence
// that the AMDGPU memory legalizer turns into `s_waitcnt lgkmcnt(0)`.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  // The late HCU pass has independently proved that the future LDS reads may
  // outlive publication, so this barrier must not add the LDS drain.
  // CHECK-LABEL: llvm.func @deferred
  // CHECK-NOT: llvm.fence
  // CHECK: rocdl.s.barrier
  tt.func public @deferred() {
    ttg.barrier local {hcu.block_pingpong.drop_lgkmcnt}
    tt.return
  }

  // An unproved publication keeps the normal LDS drain.
  // CHECK-LABEL: llvm.func @conservative
  // CHECK: llvm.fence syncscope("workgroup") release
  // CHECK: rocdl.s.barrier
  tt.func public @conservative() {
    ttg.barrier local
    tt.return
  }
}
