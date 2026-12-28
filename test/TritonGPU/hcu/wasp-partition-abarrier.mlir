// RUN: split-file %s %t
// RUN: triton-opt %t/wasp-partition-abarrier-user-priority.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=USER-PRIO
// RUN: triton-opt %t/wasp-partition-abarrier-asm-init-input.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=FREE
// RUN: triton-opt %t/wasp-partition-abarrier-asm-init-literal.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=FREE
// RUN: triton-opt %t/wasp-partition-abarrier-asm-sbarrier.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=ASM-SB-LEGACY
// RUN: triton-opt %t/wasp-partition-abarrier-asm-sbarrier.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=ASM-SB
// RUN: triton-opt %t/wasp-partition-abarrier-asm-seq.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=NATIVE
// RUN: triton-opt %t/wasp-partition-abarrier-intrinsic-seq.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=NATIVE
// RUN: triton-opt %t/wasp-partition-abarrier-scope.mlir --split-input-file --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=LEGACY-SCOPE
// RUN: triton-opt %t/wasp-partition-abarrier-same-group.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=LEGACY-LOCAL
// RUN: triton-opt %t/wasp-partition-abarrier-same-group.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=SAME
// RUN: triton-opt %t/wasp-partition-abarrier-scope.mlir --split-input-file --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=SCOPE
// RUN: triton-opt %t/wasp-partition-abarrier-sparse-fallback.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=SPARSE
// RUN: triton-opt %t/wasp-partition-abarrier-pending-mls-bps.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=BPS
// RUN: triton-opt %t/wasp-partition-abarrier-outer-loop.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=FALLBACK
// RUN: triton-opt %t/wasp-partition-abarrier-outer-loop.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=NATIVE
// RUN: triton-opt %t/wasp-partition-abarrier-multi-ws.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=FALLBACK
// RUN: triton-opt %t/wasp-partition-abarrier-multi-ws.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=NATIVE
// RUN: triton-opt %t/wasp-partition-abarrier-call-intrinsic.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=INTRINSIC
// RUN: triton-opt %t/wasp-partition-abarrier-pending-memory.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=MEMORY
// RUN: triton-opt %t/wasp-partition-abarrier-struct-asm.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=FREE
// RUN: triton-opt %t/wasp-partition-abarrier-narrow-wrap.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=INIT-ONLY
// RUN: triton-opt %t/wasp-partition-abarrier-opaque-call.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=NATIVE
// RUN: triton-opt %t/wasp-partition-abarrier-prio3.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=PRIO
// RUN: triton-opt %t/wasp-partition-abarrier-prio-unknown.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=PRIO
// RUN: triton-opt %t/wasp-partition-abarrier-free-id.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=FREE
// RUN: triton-opt %t/wasp-partition-abarrier-exhausted.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=NOFREE
// RUN: triton-opt %t/wasp-partition-abarrier-partial-exhausted.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=PARTIAL-NOFREE
// RUN: not triton-opt %t/wasp-partition-abarrier-dynamic.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' 2>&1 | FileCheck %s --check-prefix=CONSTANT-ID
// RUN: triton-opt %t/wasp-partition-abarrier-exhausted.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=FALLBACK
// RUN: triton-opt %t/wasp-partition-abarrier-dynamic.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=FALLBACK

// RUN: triton-opt %t/wasp-partition-abarrier-free-id.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=PREAMBLE
// RUN: triton-opt %t/shared-pingpong.mlir -triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' -tritonhcu-disable-ebarrier | FileCheck %s --check-prefix=PINGPONG
// RUN: triton-opt %t/shared-pingpong.mlir -triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=false' | FileCheck %s --check-prefix=PINGPONG-EB
// RUN: triton-opt %t/wasp-partition-abarrier-wdra.mlir --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=true disable-ebarrier=true' | FileCheck %s --check-prefix=WDRA
// RUN: triton-opt %t/wasp-partition-abarrier-asm-braced-comment.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=FREE
// RUN: triton-opt %t/wasp-partition-abarrier-multi-ws.mlir --convert-scf-to-cf --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=false disable-ebarrier=true' | FileCheck %s --check-prefix=MULTI-WS
// RUN: triton-opt %t/wasp-partition-abarrier-mxfp8-consumer-deadlock.mlir --convert-scf-to-cf --convert-index-to-llvm --allocate-shared-memory --tritonhcu-allocate-scale-buffer --convert-triton-hcu-to-llvm='arch=gfx946' --triton-hcu-convert-warp-specialize-to-llvm='arch=gfx946 wdra-enabled=true disable-ebarrier=true' | FileCheck %s --check-prefix=MXFP8-CONSUMER

// User IDs 0,2,4 are occupied. Two independent participant domains require
// distinct free IDs, and must keep their actual participant counts (4 and 8).
// The dynamic loop must use the token returned by arrive, not a reset phase.
// Whole-CTA lifecycle s_barrier operations remain legal.
// FREE-LABEL: llvm.func @partition_ab
// FREE-NEXT: {{.*}}rocdl.hcu.get.wave.id
// FREE-NEXT: llvm.switch
// FREE: %[[INIT1:.*]] = llvm.mlir.constant(1 : i32)
// FREE: rocdl.hcu.s.abarrier.init %[[INIT1]], 4
// FREE: %[[INIT3:.*]] = llvm.mlir.constant(3 : i32)
// FREE: rocdl.hcu.s.abarrier.init %[[INIT3]], 8
// FREE: %[[ID1:.*]] = llvm.mlir.constant(1 : i32)
// FREE-NEXT: %[[TOKEN1:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[ID1]], 1
// FREE-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[ID1]], %[[TOKEN1]]
// FREE: rocdl.hcu.s.abarrier.inv
// FREE: rocdl.hcu.s.abarrier.inv
// FREE: %[[ID3:.*]] = llvm.mlir.constant(3 : i32)
// FREE-NEXT: %[[TOKEN3:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[ID3]], 1
// FREE-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[ID3]], %[[TOKEN3]]
// FREE-NOT: ttg.warp_specialize
// INTRINSIC-LABEL: llvm.func @partition_ab
// INTRINSIC: llvm.mlir.constant(1 : i32)
// INTRINSIC: rocdl.hcu.s.abarrier.init
// INTRINSIC: rocdl.hcu.s.abarrier.try.wait
// NOFREE-LABEL: llvm.func @partition_ab
// NOFREE-COUNT-16: rocdl.hcu.s.abarrier.init
// NOFREE-NOT: rocdl.hcu.s.abarrier.init
// NOFREE-NOT: rocdl.hcu.s.abarrier.arrive
// NOFREE-NOT: rocdl.hcu.s.abarrier.try.wait
// NOFREE-NOT: rocdl.hcu.s.abarrier.inv
// NOFREE-NOT: ttg.warp_specialize
// PARTIAL-NOFREE-LABEL: llvm.func @partition_ab
// PARTIAL-NOFREE-COUNT-15: rocdl.hcu.s.abarrier.init
// PARTIAL-NOFREE-NOT: rocdl.hcu.s.abarrier.init
// PARTIAL-NOFREE-NOT: rocdl.hcu.s.abarrier.arrive
// PARTIAL-NOFREE-NOT: rocdl.hcu.s.abarrier.try.wait
// PARTIAL-NOFREE-NOT: rocdl.hcu.s.abarrier.inv
// PARTIAL-NOFREE-NOT: ttg.warp_specialize
// CONSTANT-ID: Abarrier initialization requires a constant ID in [0, 16)
// FALLBACK-LABEL: llvm.func @partition_ab
// FALLBACK: rocdl.hcu.s.ebarrier.sync
// FALLBACK-NOT: ttg.warp_specialize
// WDRA-LABEL: llvm.func @wdra_partition_ab
// WDRA: rocdl.hcu.wdra.init
// WDRA: %[[WID:.*]] = rocdl.hcu.get.wave.id
// WDRA: llvm.switch %[[WID]] : i32, ^bb{{[0-9]+}} [
// WDRA-NEXT: 0: ^[[P0_ENTRY:bb[0-9]+]],
// WDRA-NEXT: 1: ^[[P0_ENTRY]],
// WDRA-NEXT: 2: ^[[P0_ENTRY]],
// WDRA-NEXT: 3: ^[[P0_ENTRY]],
// WDRA: ^[[P0_ENTRY]]:
// WDRA-NEXT: %[[R0:.*]] = llvm.mlir.constant(64 : i16) : i16
// WDRA-NEXT: rocdl.hcu.s.set.vgpr.size %[[R0]]
// WDRA-NEXT: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
// WDRA-NEXT: %[[IS0:.*]] = llvm.icmp "eq" %[[WID]], %[[ZERO]]
// WDRA-NEXT: llvm.cond_br %[[IS0]], ^[[INIT:bb[0-9]+]], ^[[AFTER:bb[0-9]+]]
// WDRA: ^[[INIT]]:
// WDRA-COUNT-2: rocdl.hcu.s.abarrier.init
// WDRA: rocdl.hcu.s.abarrier.inv
// WDRA: rocdl.hcu.s.abarrier.inv
// WDRA: llvm.return
// WDRA: rocdl.hcu.s.set.vgpr.size {block_id = 0 : i32}
// WDRA: rocdl.hcu.s.abarrier.try.wait
// WDRA: ; mma_epilogue_partition_1
// WDRA-NEXT: llvm.return
// MULTI-WS-LABEL: llvm.func @partition_ab
// MULTI-WS: rocdl.hcu.s.abarrier.init {{.*}}, 4
// MULTI-WS: rocdl.hcu.s.abarrier.init {{.*}}, 8
// MULTI-WS-NOT: rocdl.hcu.s.abarrier.init

// End-to-end regression modeled after the MXFP8 BM128 4-partition WDRA WASP
// deadlock case: 13 user abarriers (IDs 0..12) leave 13/14 free; producers
// (partitions 0..1) have no compiler barriers while consumers (partitions 2..3)
// get compiler-inserted ScaleMembar and cross-warp convert_layout barriers.
// All consumer compiler barriers must lower to partition-local abarriers 13/14
// so consumers never block on whole-CTA s_barrier while producers wait on EMPTY
// credits, while explicit whole-CTA teardown inline-asm s_barrier survives.
// MXFP8-CONSUMER-LABEL: llvm.func @mxfp8_wasp_consumer_barriers
// MXFP8-CONSUMER: rocdl.hcu.wdra.init {branch1 = 8 : i16, branch2 = 24 : i16, branch3 = 240 : i16, branch4 = 240 : i16}
// MXFP8-CONSUMER: rocdl.hcu.s.set.vgpr.size
// MXFP8-CONSUMER: %[[C13:.*]] = llvm.mlir.constant(13 : i32)
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.init %[[C13]], 4
// MXFP8-CONSUMER-NEXT: %[[C14:.*]] = llvm.mlir.constant(14 : i32)
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.init %[[C14]], 4
// MXFP8-CONSUMER: llvm.inline_asm {{.*}}"s_abarrier_init 0, 4{{.*}}s_abarrier_init 12, 4
// MXFP8-CONSUMER: llvm.inline_asm {{.*}}"s_barrier
// MXFP8-CONSUMER: %[[INV13:.*]] = llvm.mlir.constant(13 : i32)
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.inv %[[INV13]]
// MXFP8-CONSUMER-NEXT: %[[INV14:.*]] = llvm.mlir.constant(14 : i32)
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.inv %[[INV14]]
// MXFP8-CONSUMER: rocdl.hcu.s.set.vgpr.size {block_id = 0 : i32}
// MXFP8-CONSUMER: llvm.inline_asm {{.*}}"s_barrier
// MXFP8-CONSUMER: rocdl.hcu.s.set.vgpr.size {block_id = 1 : i32}
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: %[[P2A:.*]] = llvm.mlir.constant(13 : i32)
// MXFP8-CONSUMER-NEXT: %[[P2AT:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P2A]], 1
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P2A]], %[[P2AT]]
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: %[[P2B:.*]] = llvm.mlir.constant(13 : i32)
// MXFP8-CONSUMER-NEXT: %[[P2BT:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P2B]], 1
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P2B]], %[[P2BT]]
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: %[[P2C:.*]] = llvm.mlir.constant(13 : i32)
// MXFP8-CONSUMER-NEXT: %[[P2CT:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P2C]], 1
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P2C]], %[[P2CT]]
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: llvm.inline_asm {{.*}}"s_barrier
// MXFP8-CONSUMER: ; mma_epilogue_partition_2
// MXFP8-CONSUMER: rocdl.hcu.s.set.vgpr.size {block_id = 2 : i32}
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: %[[P3A:.*]] = llvm.mlir.constant(14 : i32)
// MXFP8-CONSUMER-NEXT: %[[P3AT:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P3A]], 1
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P3A]], %[[P3AT]]
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: %[[P3B:.*]] = llvm.mlir.constant(14 : i32)
// MXFP8-CONSUMER-NEXT: %[[P3BT:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P3B]], 1
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P3B]], %[[P3BT]]
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: %[[P3C:.*]] = llvm.mlir.constant(14 : i32)
// MXFP8-CONSUMER-NEXT: %[[P3CT:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P3C]], 1
// MXFP8-CONSUMER-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P3C]], %[[P3CT]]
// MXFP8-CONSUMER-NOT: rocdl.barrier
// MXFP8-CONSUMER: llvm.inline_asm {{.*}}"s_barrier
// MXFP8-CONSUMER: ; mma_epilogue_partition_3
// MXFP8-CONSUMER-NOT: ttg.warp_specialize

// Kernel-authored priorities survive; no downgrade or restore is inserted.
// PRIO-LABEL: llvm.func @partition_ab
// PRIO-NOT: rocdl.s.setprio
// PRIO: rocdl.s.setprio 3
// PRIO-NOT: rocdl.s.setprio
// PRIO: rocdl.hcu.s.abarrier.arrive
// PRIO-NOT: rocdl.s.setprio
// PRIO: rocdl.hcu.s.abarrier.try.wait
// PRIO-NOT: rocdl.s.setprio

// Preserve surrounding memory operations without adding blanket counter waits.
// This lowering fixture is not a runnable kernel: the caller owns LDS storage.
// MEMORY: llvm.load volatile
// MEMORY: llvm.load volatile
// MEMORY: llvm.store volatile
// MEMORY-NOT: rocdl.s.waitcnt
// MEMORY: %[[PHASE:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[BARRIER:.*]], 1
// MEMORY-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[BARRIER]], %[[PHASE]]
// MEMORY: llvm.store volatile

// NATIVE-LABEL: llvm.func @partition_ab
// NATIVE: rocdl.hcu.s.abarrier.init
// NATIVE: rocdl.hcu.s.abarrier.try.wait
// NATIVE-NOT: ttg.warp_specialize

// BPS-LABEL: llvm.func @pending_mls_bps
// BPS: rocdl.hcu.s.abarrier.seq
// BPS-NEXT: rocdl.matrix.load.64x16.b8
// BPS-NEXT: {{.*}}rocdl.hcu.s.abarrier.arrive
// BPS-NOT: rocdl.s.waitcnt
// BPS: rocdl.hcu.s.abarrier.arrive
// BPS: rocdl.hcu.s.abarrier.try.wait
// BPS: llvm.load volatile

// SPARSE: %[[EB6:.*]] = llvm.mlir.constant(6 : i32)
// SPARSE-NEXT: rocdl.hcu.s.ebarrier.sync %[[EB6]], 4
// SPARSE: %[[EB8:.*]] = llvm.mlir.constant(8 : i32)
// SPARSE-NEXT: rocdl.hcu.s.ebarrier.sync %[[EB8]], 4

// Only barriers inside explicit partition regions are converted. Outer CTA
// barriers and AB lifecycle publication/retirement retain native s_barrier.
// SCOPE-LABEL: llvm.func @partition_scope
// SCOPE: llvm.switch
// SCOPE: rocdl.hcu.s.abarrier.init
// SCOPE: llvm.inline_asm has_side_effects{{.*}}outside_before
// SCOPE-NEXT: rocdl.s.barrier
// SCOPE-NOT: rocdl.hcu.s.abarrier
// SCOPE: llvm.inline_asm has_side_effects{{.*}}outside_after
// SCOPE: rocdl.hcu.s.abarrier.arrive
// SCOPE: rocdl.hcu.s.abarrier.try.wait
// SCOPE: rocdl.s.barrier
// SCOPE: rocdl.hcu.s.abarrier.inv
// SCOPE: llvm.return
// SCOPE: rocdl.hcu.s.abarrier.arrive
// SCOPE: rocdl.hcu.s.abarrier.try.wait
// SCOPE: llvm.return
// SCOPE-LABEL: llvm.func @non_wasp_scope
// SCOPE-NOT: rocdl.hcu.s.abarrier
// SCOPE: rocdl.s.barrier
// SCOPE: llvm.return
// SCOPE-NOT: rocdl.hcu.s.abarrier

// SCOPE-LABEL: llvm.func @no_partition_barriers
// SCOPE-NOT: rocdl.hcu.s.abarrier
// SCOPE: llvm.return
// SCOPE-NOT: rocdl.hcu.s.abarrier

// Equal wave counts in two partitions do not make them the same group. Reuse
// ID0 for two local rendezvous in partition0 and ID1 for those in partition1.
// SAME-LABEL: llvm.func @same_group
// SAME-NEXT: {{.*}}rocdl.hcu.get.wave.id
// SAME-NEXT: llvm.switch
// SAME: llvm.cond_br {{.*}}, ^[[INIT_BLOCK:bb[0-9]+]], ^{{bb[0-9]+}}
// SAME-NEXT: ^[[INIT_BLOCK]]:
// SAME-NEXT: %[[INIT0:.*]] = llvm.mlir.constant(0 : i32)
// SAME-NEXT: rocdl.hcu.s.abarrier.init %[[INIT0]], 4
// SAME-NEXT: %[[INIT1:.*]] = llvm.mlir.constant(1 : i32)
// SAME-NEXT: rocdl.hcu.s.abarrier.init %[[INIT1]], 4
// SAME-NOT: rocdl.hcu.s.abarrier.init
// SAME: %[[P0A:.*]] = llvm.mlir.constant(0 : i32)
// SAME-NEXT: %[[T0A:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P0A]], 1
// SAME-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P0A]], %[[T0A]]
// SAME: %[[P0B:.*]] = llvm.mlir.constant(0 : i32)
// SAME-NEXT: %[[T0B:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P0B]], 1
// SAME-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P0B]], %[[T0B]]
// SAME: rocdl.hcu.s.abarrier.inv
// SAME: rocdl.hcu.s.abarrier.inv
// SAME: %[[P1A:.*]] = llvm.mlir.constant(1 : i32)
// SAME-NEXT: %[[T1A:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P1A]], 1
// SAME-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P1A]], %[[T1A]]
// SAME: %[[P1B:.*]] = llvm.mlir.constant(1 : i32)
// SAME-NEXT: %[[T1B:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[P1B]], 1
// SAME-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[P1B]], %[[T1B]]

// LEGACY-LOCAL-LABEL: llvm.func @same_group
// LEGACY-LOCAL-NOT: rocdl.hcu.s.abarrier
// LEGACY-LOCAL: rocdl.hcu.s.ebarrier.sync
// LEGACY-LOCAL-NOT: rocdl.hcu.s.abarrier
// LEGACY-LOCAL: llvm.return
// LEGACY-LOCAL-NOT: rocdl.hcu.s.abarrier

// Legacy preamble/default-region barriers keep EB4 and partition0's count.
// LEGACY-SCOPE-LABEL: llvm.func @partition_scope
// LEGACY-SCOPE: llvm.inline_asm has_side_effects{{.*}}outside_before
// LEGACY-SCOPE-NEXT: %[[PRE:.*]] = llvm.mlir.constant(4 : i32)
// LEGACY-SCOPE-NEXT: rocdl.hcu.s.ebarrier.sync %[[PRE]], 4
// LEGACY-SCOPE: %[[POST:.*]] = llvm.mlir.constant(4 : i32)
// LEGACY-SCOPE-NEXT: rocdl.hcu.s.ebarrier.sync %[[POST]], 4
// LEGACY-SCOPE-NEXT: llvm.inline_asm has_side_effects{{.*}}outside_after
// LEGACY-SCOPE-LABEL: llvm.func @non_wasp_scope
// LEGACY-SCOPE-NEXT: rocdl.s.barrier

// User-controlled inline-assembly s_barrier must remain untouched in both modes.
// ASM-SB-LABEL: llvm.func @same_group
// ASM-SB: llvm.inline_asm has_side_effects{{.*}}"s_barrier
// ASM-SB: rocdl.hcu.s.abarrier.arrive
// ASM-SB: llvm.inline_asm has_side_effects{{.*}}"s_barrier
// ASM-SB: rocdl.hcu.s.abarrier.arrive
// ASM-SB-LEGACY-LABEL: llvm.func @same_group
// ASM-SB-LEGACY-NOT: rocdl.hcu.s.abarrier
// ASM-SB-LEGACY: llvm.inline_asm has_side_effects{{.*}}"s_barrier
// ASM-SB-LEGACY: rocdl.hcu.s.ebarrier.sync
// ASM-SB-LEGACY: llvm.inline_asm has_side_effects{{.*}}"s_barrier
// ASM-SB-LEGACY: rocdl.hcu.s.ebarrier.sync
// ASM-SB-LEGACY-NOT: rocdl.hcu.s.abarrier

// Only initialized IDs1/2 are reserved; later dynamic arithmetic adds no IDs.
// INIT-ONLY-LABEL: llvm.func @partition_ab
// INIT-ONLY: llvm.cond_br {{.*}}, ^[[INIT_BLOCK:bb[0-9]+]], ^{{bb[0-9]+}}
// INIT-ONLY-NEXT: ^[[INIT_BLOCK]]:
// INIT-ONLY-NEXT: %[[FREE0:.*]] = llvm.mlir.constant(0 : i32)
// INIT-ONLY-NEXT: rocdl.hcu.s.abarrier.init %[[FREE0]], 4
// INIT-ONLY-NEXT: %[[FREE3:.*]] = llvm.mlir.constant(3 : i32)
// INIT-ONLY-NEXT: rocdl.hcu.s.abarrier.init %[[FREE3]], 8
// INIT-ONLY: rocdl.hcu.s.abarrier.try.wait

// USER-PRIO-LABEL: llvm.func @same_group
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.s.setprio 2
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.arrive
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.try.wait
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.s.setprio 1
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.arrive
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.try.wait
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.s.setprio 0
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.arrive
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.try.wait
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.s.setprio 3
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.arrive
// USER-PRIO-NOT: rocdl.s.setprio
// USER-PRIO: rocdl.hcu.s.abarrier.try.wait
// USER-PRIO-NOT: rocdl.s.setprio

// Compiler IDs1/3 and user initialization share the entry preamble. Preserve the
// user's initial arrival after ID0 init, contributing four credits from one wave.
// PREAMBLE-LABEL: llvm.func @partition_ab
// PREAMBLE-NEXT: {{.*}}rocdl.hcu.get.wave.id
// PREAMBLE-NEXT: llvm.switch
// PREAMBLE: rocdl.hcu.s.abarrier.init {{.*}}, 4
// PREAMBLE: rocdl.hcu.s.abarrier.init {{.*}}, 8
// PREAMBLE: %[[USER0:.*]] = llvm.mlir.constant(0 : i32)
// PREAMBLE: rocdl.hcu.s.abarrier.init %[[USER0]], 4
// PREAMBLE: rocdl.hcu.s.abarrier.arrive i32, %[[USER0]], 4
// PREAMBLE: rocdl.hcu.s.abarrier.init {{.*}}, 4
// PREAMBLE: rocdl.hcu.s.abarrier.init {{.*}}, 4
// PREAMBLE: rocdl.s.barrier

// Both consumer partitions must use the same AB initialized for eight waves.
// PINGPONG-LABEL: llvm.func @shared_pingpong
// PINGPONG-NOT: rocdl.hcu.s.abarrier.init
// PINGPONG: llvm.cond_br {{.*}}, ^[[PING_INIT:bb[0-9]+]], ^{{bb[0-9]+}}
// PINGPONG-NEXT: ^[[PING_INIT]]:
// PINGPONG-NEXT: %[[INIT:.*]] = llvm.mlir.constant(0 : i32)
// PINGPONG-NEXT: rocdl.hcu.s.abarrier.init %[[INIT]], 8
// PINGPONG-NOT: rocdl.hcu.s.abarrier.init
// PINGPONG: rocdl.hcu.s.abarrier.inv
// PINGPONG-NOT: rocdl.hcu.s.abarrier.inv
// PINGPONG: %[[MAIN:.*]] = llvm.mlir.constant(0 : i32)
// PINGPONG-NEXT: %[[MAIN_PHASE:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[MAIN]], 1
// PINGPONG-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[MAIN]], %[[MAIN_PHASE]]
// PINGPONG: %[[TAIL:.*]] = llvm.mlir.constant(0 : i32)
// PINGPONG-NEXT: %[[TAIL_PHASE:.*]] = rocdl.hcu.s.abarrier.arrive i32, %[[TAIL]], 1
// PINGPONG-NEXT: rocdl.hcu.s.abarrier.try.wait i32, %[[TAIL]], %[[TAIL_PHASE]]
// PINGPONG-EB-LABEL: llvm.func @shared_pingpong
// PINGPONG-EB: %[[PING_MAIN:.*]] = llvm.mlir.constant(1 : i32)
// PINGPONG-EB-NEXT: rocdl.hcu.s.ebarrier.sync %[[PING_MAIN]], 8
// PINGPONG-EB: %[[PING_TAIL:.*]] = llvm.mlir.constant(1 : i32)
// PINGPONG-EB-NEXT: rocdl.hcu.s.ebarrier.sync %[[PING_TAIL]], 8

//--- wasp-partition-abarrier-user-priority.mlir
// Two distinct physical groups, both four waves; one AB per exact region.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @same_group() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.s.setprio 2
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.setprio 1
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.setprio 0
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.setprio 3
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-asm-init-input.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    %id2 = llvm.mlir.constant(2 : i32) : i32
    %id4 = llvm.mlir.constant(4 : i32) : i32
    %sink = llvm.inline_asm has_side_effects "s_abarrier_init $1, 4\0As_abarrier_init $2, 4\0As_abarrier_init $3, 4\0As_mov_b32 $0, 0", "=s,s,s,s,~{memory}" %id0, %id2, %id4 : (i32, i32, i32) -> i32
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-asm-init-literal.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    llvm.inline_asm has_side_effects ".Luser_init: s_abarrier_init 0, 4\0As_abarrier_init 2, 4\0As_abarrier_init 4, 4\0As_abarrier_init 0, 4", "~{memory}" : () -> ()
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-asm-sbarrier.mlir
// Two distinct physical groups, both four waves; one AB per exact region.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @same_group() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      %user = llvm.inline_asm has_side_effects "s_barrier\0As_mov_b32 $0, 0", "=s,~{memory}" : () -> i32
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    partition1() num_warps(4) {
      %user = llvm.inline_asm has_side_effects "s_barrier\0As_mov_b32 $0, 0", "=s,~{memory}" : () -> i32
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-asm-seq.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        %localid = llvm.mlir.constant(4 : i32) : i32
        llvm.inline_asm has_side_effects "s_abarrier_seq $0", "s,~{memory}" %localid : (i32) -> ()
        %phase = rocdl.hcu.s.abarrier.arrive i32, %localid, 1
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-intrinsic-seq.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        %localid = llvm.mlir.constant(4 : i32) : i32
        llvm.call_intrinsic "llvm.hcu.s.abarrier.seq"(%localid) : (i32) -> ()
        %phase = rocdl.hcu.s.abarrier.arrive i32, %localid, 1
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-scope.mlir
// Compile-only scope fixture; no device execution is implied.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_scope() {
    llvm.inline_asm has_side_effects "; outside_before", "" : () -> ()
    rocdl.s.barrier
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    partition1() num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : () -> ()
    rocdl.s.barrier
    llvm.inline_asm has_side_effects "; outside_after", "" : () -> ()
    llvm.return
  }
}

// -----

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @non_wasp_scope() {
    rocdl.s.barrier
    llvm.return
  }
}

// -----

// An empty collection must not allocate or initialize compiler-owned ABs.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @no_partition_barriers() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) { ttg.warp_return }
    partition1() num_warps(4) { ttg.warp_return }
    : () -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-same-group.mlir
// Two distinct physical groups, both four waves; one AB per exact region.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @same_group() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-sparse-fallback.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %unknown = rocdl.hcu.s.abarrier.arrive i32, %n, 1
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4, 8>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(4) {
      ttg.warp_return
    }
    partition2(%count: i32) num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-pending-mls-bps.mlir
// Native MLS BPS completion probe. Compile-only; callers own descriptor and LDS.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "hip:gfx946"} {
 llvm.func @pending_mls_bps(%descriptor: vector<4xi32>, %lds: !llvm.ptr<3>, %out: !llvm.ptr<1>) {
  %ready = llvm.mlir.constant(8 : i32) : i32
  rocdl.hcu.s.abarrier.init %ready, 4
  ttg.warp_specialize(%descriptor, %lds, %out) attributes {warpGroupStartIds = array<i32: 0, 4>}
  default { ttg.warp_yield }
  partition0(%d: vector<4xi32>, %l: !llvm.ptr<3>, %o: !llvm.ptr<1>) num_warps(4) {
   %id = llvm.mlir.constant(8 : i32) : i32
   rocdl.hcu.s.abarrier.seq %id
   rocdl.matrix.load.64x16.b8 %d, %l[0, false, false, false, false, true] : vector<4xi32>, <3>
   %arrival = rocdl.hcu.s.abarrier.arrive i32, %id, 1
   rocdl.s.barrier {hcu.partition_barrier}
   %value = llvm.load volatile %l : !llvm.ptr<3> -> i32
   llvm.store volatile %value, %o : i32, !llvm.ptr<1>
   ttg.warp_return
  }
  partition1(%d: vector<4xi32>, %l: !llvm.ptr<3>, %o: !llvm.ptr<1>) num_warps(4) { ttg.warp_return }
  : (vector<4xi32>, !llvm.ptr<3>, !llvm.ptr<1>) -> ()
  llvm.return
 }
}

//--- wasp-partition-abarrier-outer-loop.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    %id2 = llvm.mlir.constant(2 : i32) : i32
    %id4 = llvm.mlir.constant(4 : i32) : i32
    %outer0 = arith.constant 0 : i32
    %outer1 = arith.constant 1 : i32
    scf.for %iter = %outer0 to %n step %outer1 : i32 {
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    }
    llvm.return
  }
}

//--- wasp-partition-abarrier-multi-ws.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    %id2 = llvm.mlir.constant(2 : i32) : i32
    %id4 = llvm.mlir.constant(4 : i32) : i32
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-call-intrinsic.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    %four = llvm.mlir.constant(4 : i32) : i32
    llvm.call_intrinsic "llvm.hcu.s.abarrier.init"(%id0, %four) : (i32, i32) -> ()
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-pending-memory.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32, %global: !llvm.ptr<1>, %lds: !llvm.ptr<3>) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    ttg.warp_specialize(%n, %global, %lds) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32, %g: !llvm.ptr<1>, %l: !llvm.ptr<3>) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        %vm = llvm.load volatile %g : !llvm.ptr<1> -> i32
        %ds = llvm.load volatile %l : !llvm.ptr<3> -> i32
        llvm.store volatile %vm, %l : i32, !llvm.ptr<3>
        llvm.store volatile %ds, %g : i32, !llvm.ptr<1>
        rocdl.s.barrier {hcu.partition_barrier}
        %published = llvm.load volatile %g : !llvm.ptr<1> -> i32
        llvm.store volatile %published, %l : i32, !llvm.ptr<3>
        llvm.store volatile %ds, %g : i32, !llvm.ptr<1>
      }
      ttg.warp_return
    }
    partition1(%count: i32, %g: !llvm.ptr<1>, %l: !llvm.ptr<3>) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32, !llvm.ptr<1>, !llvm.ptr<3>) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-struct-asm.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    %id2 = llvm.mlir.constant(2 : i32) : i32
    %id4 = llvm.mlir.constant(4 : i32) : i32
    %pair = llvm.inline_asm has_side_effects "s_abarrier_init $2, 4\0As_abarrier_init $3, 4\0As_abarrier_init $4, 4\0As_mov_b32 $0, 0\0As_mov_b32 $1, 0", "=s,=s,n,n,n,~{memory}" %id0, %id2, %id4 : (i32, i32, i32) -> !llvm.struct<(i32, i32)>
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-narrow-wrap.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %init1 = llvm.mlir.constant(1 : i32) : i32
    %init2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %init1, 4
    rocdl.hcu.s.abarrier.init %init2, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %x = llvm.trunc %count : i32 to i3
      %maskone = llvm.mlir.constant(1 : i3) : i3
      %masked = llvm.and %x, %maskone : i3
      %seven = llvm.mlir.constant(3 : i3) : i3
      %sum = llvm.add %masked, %seven : i3
      %wrapped = llvm.add %sum, %seven : i3
      %wrapped2 = llvm.add %wrapped, %seven : i3
      %id = llvm.zext %wrapped2 : i3 to i32
      %unused = rocdl.hcu.s.abarrier.arrive i32, %id, 1
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-opaque-call.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @opaque_ab()
  llvm.func @partition_ab(%n: i32) {
    llvm.call @opaque_ab() : () -> ()
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-prio3.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      rocdl.s.setprio 3
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-prio-unknown.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %condition = arith.cmpi eq, %count, %zero : i32
      scf.if %condition {
        rocdl.s.setprio 3
      }
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-free-id.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %seed = rocdl.hcu.s.abarrier.arrive i32, %id0, 1
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-exhausted.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id1 = llvm.mlir.constant(1 : i32) : i32
    rocdl.hcu.s.abarrier.init %id1, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id3 = llvm.mlir.constant(3 : i32) : i32
    rocdl.hcu.s.abarrier.init %id3, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    %id5 = llvm.mlir.constant(5 : i32) : i32
    rocdl.hcu.s.abarrier.init %id5, 4
    %id6 = llvm.mlir.constant(6 : i32) : i32
    rocdl.hcu.s.abarrier.init %id6, 4
    %id7 = llvm.mlir.constant(7 : i32) : i32
    rocdl.hcu.s.abarrier.init %id7, 4
    %id8 = llvm.mlir.constant(8 : i32) : i32
    rocdl.hcu.s.abarrier.init %id8, 4
    %id9 = llvm.mlir.constant(9 : i32) : i32
    rocdl.hcu.s.abarrier.init %id9, 4
    %id10 = llvm.mlir.constant(10 : i32) : i32
    rocdl.hcu.s.abarrier.init %id10, 4
    %id11 = llvm.mlir.constant(11 : i32) : i32
    rocdl.hcu.s.abarrier.init %id11, 4
    %id12 = llvm.mlir.constant(12 : i32) : i32
    rocdl.hcu.s.abarrier.init %id12, 4
    %id13 = llvm.mlir.constant(13 : i32) : i32
    rocdl.hcu.s.abarrier.init %id13, 4
    %id14 = llvm.mlir.constant(14 : i32) : i32
    rocdl.hcu.s.abarrier.init %id14, 4
    %id15 = llvm.mlir.constant(15 : i32) : i32
    rocdl.hcu.s.abarrier.init %id15, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-dynamic.mlir
// Compile-only input: dynamic loops are not runtime fixtures.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      rocdl.hcu.s.abarrier.init %count, 4
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- shared-pingpong.mlir
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 64 : i32,
                   "ttg.total-num-warps" = 12 : i32,
                   ttg.target = "hip:gfx946"} {
  llvm.func @shared_pingpong() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4, 8>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier {hcu.consumer_pingpong}
      ttg.warp_return
    }
    partition2() num_warps(4) {
      rocdl.s.barrier {hcu.consumer_pingpong}
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-partial-exhausted.mlir
// Fifteen user IDs leave only one free ID for two partition groups; fall back
// cleanly without partial rewriting.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    rocdl.hcu.s.abarrier.init %id0, 4
    %id1 = llvm.mlir.constant(1 : i32) : i32
    rocdl.hcu.s.abarrier.init %id1, 4
    %id2 = llvm.mlir.constant(2 : i32) : i32
    rocdl.hcu.s.abarrier.init %id2, 4
    %id3 = llvm.mlir.constant(3 : i32) : i32
    rocdl.hcu.s.abarrier.init %id3, 4
    %id4 = llvm.mlir.constant(4 : i32) : i32
    rocdl.hcu.s.abarrier.init %id4, 4
    %id5 = llvm.mlir.constant(5 : i32) : i32
    rocdl.hcu.s.abarrier.init %id5, 4
    %id6 = llvm.mlir.constant(6 : i32) : i32
    rocdl.hcu.s.abarrier.init %id6, 4
    %id7 = llvm.mlir.constant(7 : i32) : i32
    rocdl.hcu.s.abarrier.init %id7, 4
    %id8 = llvm.mlir.constant(8 : i32) : i32
    rocdl.hcu.s.abarrier.init %id8, 4
    %id9 = llvm.mlir.constant(9 : i32) : i32
    rocdl.hcu.s.abarrier.init %id9, 4
    %id10 = llvm.mlir.constant(10 : i32) : i32
    rocdl.hcu.s.abarrier.init %id10, 4
    %id11 = llvm.mlir.constant(11 : i32) : i32
    rocdl.hcu.s.abarrier.init %id11, 4
    %id12 = llvm.mlir.constant(12 : i32) : i32
    rocdl.hcu.s.abarrier.init %id12, 4
    %id13 = llvm.mlir.constant(13 : i32) : i32
    rocdl.hcu.s.abarrier.init %id13, 4
    %id14 = llvm.mlir.constant(14 : i32) : i32
    rocdl.hcu.s.abarrier.init %id14, 4
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-wdra.mlir
// WDRA must keep s_set_vgpr_size at the head of partition 0's dispatch target
// and keep partition 1's epilogue return independent of partition 0's teardown.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 64 : i32,
                   "ttg.total-num-warps" = 8 : i32,
                   hcu.wasp_partition_regs = array<i32: 64, 192>,
                   ttg.target = "hip:gfx946"} {
  llvm.func @wdra_partition_ab() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    partition1() num_warps(4) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : () -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-asm-braced-comment.mlir
// Inline asm parser strips `//` comments and supports braced `${N}` operands.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 12 : i32, ttg.target = "hip:gfx946"} {
  llvm.func @partition_ab(%n: i32) {
    %id0 = llvm.mlir.constant(0 : i32) : i32
    %id2 = llvm.mlir.constant(2 : i32) : i32
    %id4 = llvm.mlir.constant(4 : i32) : i32
    %sink = llvm.inline_asm has_side_effects "// s_abarrier_init 1, 4\0As_abarrier_init ${1}, 4 // init 0\0As_abarrier_init ${2}, 4\0As_abarrier_init ${3}, 4\0As_mov_b32 $0, 0", "=s,s,s,s,~{memory}" %id0, %id2, %id4 : (i32, i32, i32) -> i32
    ttg.warp_specialize(%n) attributes {warpGroupStartIds = array<i32: 0, 4>}
    default { ttg.warp_yield }
    partition0(%count: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      scf.for %i = %zero to %count step %one : i32 {
        rocdl.s.barrier {hcu.partition_barrier}
      }
      ttg.warp_return
    }
    partition1(%count: i32) num_warps(8) {
      rocdl.s.barrier {hcu.partition_barrier}
      ttg.warp_return
    }
    : (i32) -> ()
    llvm.return
  }
}

//--- wasp-partition-abarrier-mxfp8-consumer-deadlock.mlir
// Distilled from the MXFP8 BM128 4-partition WDRA WASP deadlock case:
// P0/P1 produce data with user abarriers 0..12 and have no compiler barriers;
// C0/C1 (partitions 2/3) run scale_write + dot_scaled (ScaleMembar barriers)
// and cross-warp convert_layout (LLVM lowering LDS barrier), plus whole-CTA
// inline-asm s_barrier teardown across all four roles.
#blocked1 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [64, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear1 = #ttg.linear<{register = [[0, 1], [4, 0], [8, 0], [32, 0], [64, 0]], lane = [[0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0]], warp = [[0, 32], [16, 0]], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 3}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
#shared_s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {hcu.wasp_explicit_partitions = true,
                   hcu.wasp_partition_regs = array<i32: 8, 24, 240, 240>,
                   hcu.wasp_partition_warps = array<i32: 4, 4, 4, 4>,
                   "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   "ttg.threads-per-warp" = 64 : i32,
                   "ttg.total-num-warps" = 16 : i32,
                   ttg.target = "hip:gfx946"} {
  tt.func public @mxfp8_wasp_consumer_barriers(%out: !tt.ptr<i32>, %k_iters: i32) {
    %sam = ttg.local_alloc : () -> !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>
    %sbm = ttg.local_alloc : () -> !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>
    %init = tt.elementwise_inline_asm "s_abarrier_init 0, 4\0A\09s_abarrier_init 1, 4\0A\09s_abarrier_init 2, 4\0A\09s_abarrier_init 3, 4\0A\09s_abarrier_init 4, 4\0A\09s_abarrier_init 5, 4\0A\09s_abarrier_init 6, 8\0A\09s_abarrier_init 7, 8\0A\09s_abarrier_init 8, 8\0A\09s_abarrier_init 9, 4\0A\09s_abarrier_init 10, 4\0A\09s_abarrier_init 11, 4\0A\09s_abarrier_init 12, 4\0A\09s_mov_b32 $0, 0" {constraints = "=s", packed_element = 1 : i32, pure = false} -> i32
    ttg.warp_specialize(%out, %sam, %sbm, %k_iters) attributes {requestedRegisters = array<i32: 8, 24, 240, 240>, warpGroupStartIds = array<i32: 0, 4, 8, 12>}
    default {
      ttg.warp_yield
    }
    partition0(%p_out: !tt.ptr<i32>, %p_sam: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_sbm: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_k: i32) num_warps(4) {
      %join0 = tt.elementwise_inline_asm "s_barrier\0A\09s_mov_b32 $0, 0" {constraints = "=s,~{memory}", packed_element = 1 : i32, pure = false} -> i32
      ttg.warp_return
    }
    partition1(%p_out: !tt.ptr<i32>, %p_sam: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_sbm: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_k: i32) num_warps(4) {
      %join1 = tt.elementwise_inline_asm "s_barrier\0A\09s_mov_b32 $0, 0" {constraints = "=s,~{memory}", packed_element = 1 : i32, pure = false} -> i32
      ttg.warp_return
    }
    partition2(%p_out: !tt.ptr<i32>, %p_sam: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_sbm: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_k: i32) num_warps(4) {
      %z0 = arith.constant 0 : i32
      %s1 = arith.constant 1 : i32
      %a0 = arith.constant dense<0.0> : tensor<64x128xf8E4M3FN, #a>
      %b0 = arith.constant dense<0.0> : tensor<128x64xf8E4M3FN, #b>
      %acc0 = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
      %acc = scf.for %q = %z0 to %p_k step %s1 iter_args(%cur = %acc0) -> (tensor<64x64xf32, #mma>) : i32 {
        %sa = amdg.scale_write %p_sam {mode = 2 : i32} : !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable> -> !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory>
        %sb = amdg.scale_write %p_sbm {mode = 2 : i32} : !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable> -> !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory>
        %next = amdg.dot_scaled %a0 scale %sa, %b0 scale %sb, %cur lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<64x128xf8E4M3FN, #a>, !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory> * tensor<128x64xf8E4M3FN, #b>, !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory> -> tensor<64x64xf32, #mma>
        scf.yield %next : tensor<64x64xf32, #mma>
      }
      %meta = arith.constant dense<1> : tensor<128x2xi32, #blocked1>
      %cvt = ttg.convert_layout %meta : tensor<128x2xi32, #blocked1> -> tensor<128x2xi32, #linear1>
      %ptrs = tt.splat %p_out : !tt.ptr<i32> -> tensor<128x2x!tt.ptr<i32>, #linear1>
      tt.store %ptrs, %cvt : tensor<128x2x!tt.ptr<i32>, #linear1>
      %join2 = tt.elementwise_inline_asm "s_barrier\0A\09s_mov_b32 $0, 0" {constraints = "=s,~{memory}", packed_element = 1 : i32, pure = false} -> i32
      ttg.warp_return
    }
    partition3(%p_out: !tt.ptr<i32>, %p_sam: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_sbm: !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, %p_k: i32) num_warps(4) {
      %z0 = arith.constant 0 : i32
      %s1 = arith.constant 1 : i32
      %a0 = arith.constant dense<0.0> : tensor<64x128xf8E4M3FN, #a>
      %b0 = arith.constant dense<0.0> : tensor<128x64xf8E4M3FN, #b>
      %acc0 = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
      %acc = scf.for %q = %z0 to %p_k step %s1 iter_args(%cur = %acc0) -> (tensor<64x64xf32, #mma>) : i32 {
        %sa = amdg.scale_write %p_sam {mode = 2 : i32} : !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable> -> !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory>
        %sb = amdg.scale_write %p_sbm {mode = 2 : i32} : !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable> -> !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory>
        %next = amdg.dot_scaled %a0 scale %sa, %b0 scale %sb, %cur lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<64x128xf8E4M3FN, #a>, !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16}>, #amdg.scale_memory> * tensor<128x64xf8E4M3FN, #b>, !ttg.memdesc<64x4xi8, #amdg.scale<{blockShape = [32, 8], rowStride = 16, bankXor = 1}>, #amdg.scale_memory> -> tensor<64x64xf32, #mma>
        scf.yield %next : tensor<64x64xf32, #mma>
      }
      %meta = arith.constant dense<1> : tensor<128x2xi32, #blocked1>
      %cvt = ttg.convert_layout %meta : tensor<128x2xi32, #blocked1> -> tensor<128x2xi32, #linear1>
      %ptrs = tt.splat %p_out : !tt.ptr<i32> -> tensor<128x2x!tt.ptr<i32>, #linear1>
      tt.store %ptrs, %cvt : tensor<128x2x!tt.ptr<i32>, #linear1>
      %join3 = tt.elementwise_inline_asm "s_barrier\0A\09s_mov_b32 $0, 0" {constraints = "=s,~{memory}", packed_element = 1 : i32, pure = false} -> i32
      ttg.warp_return
    }
    : (!tt.ptr<i32>, !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, !ttg.memdesc<64x4xi8, #shared_s, #smem, mutable>, i32) -> ()
    tt.return
  }
}
