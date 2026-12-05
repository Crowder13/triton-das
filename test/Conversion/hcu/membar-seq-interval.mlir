// RUN: triton-opt %s --convert-scf-to-cf --allocate-shared-memory --convert-triton-hcu-to-llvm='arch=gfx946' | FileCheck %s --implicit-check-not=ttg.abarrier_seq_interval
// These are compile-only dependency fixtures, not executable copy protocols.
// seq/arrive excludes its operations from automatic synchronization analysis.
// Accesses before seq stay pending; accesses inside are never recorded.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#other = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx946", "ttg.threads-per-warp" = 64 : i32} {
  // Both the initial and inter-copy dependency are owned by seq/arrive.
  // CHECK-LABEL: llvm.func @inside_waw
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @inside_waw(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %copy1 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.return
  }

  // No seq: the original WAW barrier remains.
  // CHECK-LABEL: llvm.func @outside_waw
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @outside_waw(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %copy1 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // The internal write is user-owned, including its dependency on later reads.
  // CHECK-LABEL: llvm.func @arrive_ignores_internal_raw
  // CHECK: rocdl.hcu.s.abarrier.seq
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @arrive_ignores_internal_raw(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %value = ttg.local_load %dst : !ttg.memdesc<256xf32, #shared, #smem, mutable> -> tensor<256xf32, #blocked>
    %outbase = tt.splat %output : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %outptr = tt.addptr %outbase, %offsets : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %outptr, %value : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // The internal write does not create a WAW dependency after arrive.
  // CHECK-LABEL: llvm.func @arrive_ignores_internal_waw
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @arrive_ignores_internal_waw(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %copy1 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // Existing source barriers are preserved, even inside a seq interval.
  // CHECK-LABEL: llvm.func @explicit_inside
  // CHECK: rocdl.hcu.s.abarrier.seq
  // CHECK: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @explicit_inside(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    ttg.barrier local
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.return
  }

  // A new seq in each iteration suppresses the loop-carried self-WAW.
  // CHECK-LABEL: llvm.func @loop_local_seq
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @loop_local_seq(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    scf.for %i = %c0 to %n step %c1 : i32 {
    rocdl.hcu.s.abarrier.seq %c0
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    }
    tt.return
  }

  // Automatic wait barriers use the same interval rule.
  // CHECK-LABEL: llvm.func @ttg_wait_inside
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @ttg_wait_inside(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    %wait = ttg.async_wait {num = 0 : i32}
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.return
  }

  // The async-wait barrier outside seq remains unchanged.
  // CHECK-LABEL: llvm.func @ttg_wait_outside
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @ttg_wait_outside(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %wait = ttg.async_wait {num = 0 : i32}
    tt.return
  }

  // Automatic wait barriers use the same interval rule.
  // CHECK-LABEL: llvm.func @amdg_wait_inside
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @amdg_wait_inside(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    %wait = amdg.async_wait {num_inst = 0 : i32}
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.return
  }

  // The async-wait barrier outside seq remains unchanged.
  // CHECK-LABEL: llvm.func @amdg_wait_outside
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @amdg_wait_outside(%base: !tt.ptr<f32>, %output: !tt.ptr<f32>, %cond: i1, %n: i32) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %wait = amdg.async_wait {num_inst = 0 : i32}
    tt.return
  }
  // Only an explicit arrive closes suppression, including across opaque ops.
  // CHECK-LABEL: llvm.func @asm_inside
  // CHECK: rocdl.hcu.s.abarrier.seq
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @asm_inside(%base: !tt.ptr<f32>) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %opaque = llvm.inline_asm has_side_effects "s_nop 0", "=s" : () -> i32
    %copy1 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %copy2 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }
  // Even scratch operations inside the interval must not erase accesses
  // recorded before seq. Internal conversion synchronization is not a membar.
  // CHECK-LABEL: llvm.func @scratch_preserves_history
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @scratch_preserves_history(%base: !tt.ptr<f32>, %output: !tt.ptr<i32>) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    rocdl.hcu.s.abarrier.seq %c0
    %converted = ttg.convert_layout %offsets : tensor<256xi32, #blocked> -> tensor<256xi32, #other>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %copy1 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %outbase = tt.splat %output : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #other>
    %outptr = tt.addptr %outbase, %converted : tensor<256x!tt.ptr<i32>, #other>, tensor<256xi32, #other>
    tt.store %outptr, %converted : tensor<256x!tt.ptr<i32>, #other>
    tt.return
  }

  // User barriers inside remain in the IR but do not change outside history.
  // CHECK-LABEL: llvm.func @outside_history
  // CHECK: rocdl.hcu.s.abarrier.seq
  // CHECK: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @outside_history(%base: !tt.ptr<f32>) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %before = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    rocdl.hcu.s.abarrier.seq %c0
    ttg.barrier local
    %inside = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %after = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // Each branch owns a complete local interval; no path-state merging is needed.
  // CHECK-LABEL: llvm.func @branch_local_pairs
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @branch_local_pairs(%base: !tt.ptr<f32>, %cond: i1) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    cf.cond_br %cond, ^left, ^right
  ^left:
    rocdl.hcu.s.abarrier.seq %c0
    %copy0 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase0 = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    cf.br ^join
  ^right:
    rocdl.hcu.s.abarrier.seq %c0
    %copy1 = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase1 = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    cf.br ^join
  ^join:
    tt.return
  }

  // A try_wait inside must not inject a temporary analysis barrier either.
  // CHECK-LABEL: llvm.func @try_wait_preserves_outside_history
  // CHECK: rocdl.hcu.s.abarrier.seq
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @try_wait_preserves_outside_history(%base: !tt.ptr<f32>) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %before = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    rocdl.hcu.s.abarrier.seq %c0
    %wait = rocdl.hcu.s.abarrier.try.wait i32, %c0, %c0
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %after = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // An outer seq/arrive owns both arms and the join of an if/else.
  // CHECK-LABEL: llvm.func @outer_interval_if_else
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @outer_interval_if_else(%base: !tt.ptr<f32>, %cond: i1) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    rocdl.hcu.s.abarrier.seq %c0
    scf.if %cond {
      %left = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    } else {
      %right = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    }
    %joined = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %after = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // The interval does not clear earlier writes, even across an optional copy.
  // CHECK-LABEL: llvm.func @outside_history_through_if
  // CHECK: rocdl.hcu.s.abarrier.seq
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @outside_history_through_if(%base: !tt.ptr<f32>, %cond: i1) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %before = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    rocdl.hcu.s.abarrier.seq %c0
    scf.if %cond {
      %inside = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    }
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    %after = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // A mixed join is kernel-owned: a barrier would enter the tracked path.
  // CHECK-LABEL: llvm.func @mixed_incoming_paths
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: rocdl.hcu.s.abarrier.arrive
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.return
  tt.func public @mixed_incoming_paths(%base: !tt.ptr<f32>, %cond: i1) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    cf.cond_br %cond, ^tracked, ^untracked
  ^tracked:
    rocdl.hcu.s.abarrier.seq %c0
    cf.br ^join
  ^untracked:
    cf.br ^join
  ^join:
    %first = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %second = amdg.buffer_load_to_local %base[%offsets] into %dst : <f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    %phase = rocdl.hcu.s.abarrier.arrive i32, %c0, 1
    tt.return
  }
}
