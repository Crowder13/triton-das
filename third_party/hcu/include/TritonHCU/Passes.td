// HCU-specific pass declarations
include "mlir/Pass/PassBase.td"

def TritonHCUApplyFuncHintsAndClean : Pass<"tritonhcu-apply-func-hints-and-clean", "mlir::ModuleOp"> {
  let summary = "Apply known tt.hint.func.* effects and clean tt.hint.* (HCU)";
  let description = [{
    HCU pipeline only, before TTGIR -> LLVMIR.

    For each `tt.func`:
      - `func.args_ptr.no_alias` (explicit true) -> `llvm.noalias` on ptr args
      - `func.attr.*` (true) -> FuncOp `passthrough` with the LLVM function
        attr name (suffix after `func.attr.`, e.g. `optsize`, `noinline`)
      - then drop remaining `tt.hint.*` on that FuncOp
    Then drop ModuleOp `tt.hint.mod.flag.*` (these attrs live on the module,
    not on FuncOp). This pass does not interpret mod.flag values; any
    consumer must run earlier in the pipeline.
  }];
  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::LLVM::LLVMDialect"];
}

def TritonHCUConvertBufferLdsCopies : Pass<"tritonhcu-convert-buffer-lds-copies", "mlir::ModuleOp"> {
  let summary = "Convert eligible HCU buffer loads into buffer-to-LDS copies";
  let description = [{
    Replace a buffer load followed by a local allocation or store with a
    target-validated buffer-to-LDS copy. The pass preserves the selected
    bank-conflict-aware LDS placement. Synchronization is deliberately left
    to a subsequent synchronization or pipeline scheduling pass.
  }];
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonHCUSynchronizeBufferLdsCopies : Pass<"tritonhcu-synchronize-buffer-lds-copies", "mlir::ModuleOp"> {
  let summary = "Synchronize standalone BufferLds copies before their consumers";
  let description = [{
    Commit and wait for each wrapped buffer-to-LDS copy immediately after
    submission. Add a workgroup barrier outside warp-specialized partitions.
    Use this conservative path when no pipeline scheduler owns publication
    and slot reuse. Run after copy conversion, instead of BufferLds scheduling.
  }];
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonHCUScheduleBufferToLds : Pass<"tritonhcu-schedule-buffer-to-lds", "mlir::ModuleOp"> {
  let summary = "Schedule BufferLds publication and reuse for BlockPingpong";
  let options = [
    Option<"ldsPrefetchDistance", "lds-prefetch-distance", "unsigned", "1",
           "Number of prefetched A/B fragments">
  ];
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonHCUSelectBufferLdsConfig : Pass<"tritonhcu-select-buffer-lds-config", "mlir::ModuleOp"> {
  let summary = "Select bank-conflict-aware HCU buffer-to-LDS configurations";
  let description = [{
    After matmul acceleration has selected the final dot-operand layout, try to
    replace eligible ordinary load-to-dot conversions with an explicit HCU
    buffer-to-LDS allocation and local load. Unsupported operands are left
    unchanged for ordinary register staging.
  }];
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
}

def TritonHCUPrepareBlockPingpongLayout
    : Pass<"tritonhcu-prepare-block-pingpong-layout", "mlir::ModuleOp"> {
  let summary = "Balance BufferLds consumer fragments for BlockPingpong";
  let options = [
    Option<"globalPrefetchDistance", "global-prefetch-distance", "unsigned", "4",
           "Number of resident BufferLds generations">,
    Option<"ldsPrefetchDistance", "lds-prefetch-distance", "unsigned", "1",
           "Number of prefetched A/B fragments">
  ];
  let description = [{
    Prepare eligible MMAC consumer layouts for the G4/R1 BufferLds pipeline.
    Run after matmul acceleration and before BufferLds configuration selection,
    so producer placement is selected against the balanced consumer layout.
    Unsupported consumers and other prefetch distances are left unchanged.
  }];
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
}

def TritonHCUPrepareBlockPingpong
    : Pass<"tritonhcu-prepare-block-pingpong", "mlir::ModuleOp"> {
  let summary = "Prepare HCU buffer-load loops for BlockPingpong";
  let options = [
    Option<"globalPrefetchDistance", "global-prefetch-distance", "unsigned", "4",
           "Number of resident BufferLds generations">,
    Option<"ldsPrefetchDistance", "lds-prefetch-distance", "unsigned", "1",
           "Number of prefetched A/B fragments">
  ];
  let description = [{
    Match structurally supported HCU BufferLoad-only BlockPingpong GEMM tiles
    and annotate each loop with its AMD pipeline stages and LDS buffer count.
    Ordinary producers retain three stages and two buffers; BufferLds uses
    the configured prefetch distances. This pass does not reorder instructions.
  }];
  let dependentDialects = [
    "mlir::triton::amdgpu::TritonAMDGPUDialect"
  ];
}

def TritonHCUBlockPingpong
    : Pass<"tritonhcu-block-pingpong", "mlir::ModuleOp"> {
  let summary = "Schedule HCU BufferLoad loops as BlockPingpong phases";
  let options = [
    Option<"globalPrefetchDistance", "global-prefetch-distance", "unsigned", "4",
           "Number of resident BufferLds generations">,
    Option<"ldsPrefetchDistance", "lds-prefetch-distance", "unsigned", "1",
           "Number of prefetched A/B fragments">
  ];
  let description = [{
    Reorder an HCU-marked, AMD-pipelined BufferLoad GEMM loop into the
    split-BK M0-D0-M1-D1 or whole-BK M-D phase sequence, add asymmetric wave
    synchronization and priority boundaries, and request late 2K loop
    unrolling.
  }];
  let dependentDialects = [
    "mlir::gpu::GPUDialect",
    "mlir::ROCDL::ROCDLDialect",
    "mlir::triton::amdgpu::TritonAMDGPUDialect"
  ];
}

def TritonHCUFinalizeBlockPingpong
    : Pass<"tritonhcu-finalize-block-pingpong", "mlir::ModuleOp"> {
  let summary = "Expose static HCU BlockPingpong LDS buffers";
  let description = [{
    Run after late 2K loop unrolling and canonicalization. The two cloned BK
    steps make LDS slot parity static, allowing this pass to replace each
    combined two-slot allocation with independent slot0 and slot1 allocations.
    This exposes non-aliasing current/next buffers to allocation and membar
    analysis without re-running the BlockPingpong phase scheduler.
  }];
  let dependentDialects = [
    "mlir::triton::amdgpu::TritonAMDGPUDialect"
  ];
}

def TritonHCUPackBit8LoopCarriers
    : Pass<"tritonhcu-pack-bit8-loop-carriers", "mlir::ModuleOp"> {
  let summary = "Keep 8-bit loop-carried values packed in i32";
  let description = [{
    After control-flow lowering to the LLVM dialect, pack homogeneous i8
    aggregates crossing loop backedges into i32 words. This preserves packed
    loads across software-pipelined iterations and avoids byte extraction and
    repacking before FP8 conversion. The transformation preserves every bit
    and applies independently of the frontend operator and loop schedule.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def TritonHCUPackBlockPingpongBit8
    : Pass<"tritonhcu-pack-block-pingpong-bit8", "mlir::ModuleOp"> {
  let summary = "Keep 8-bit BlockPingpong loop-carried values packed in i32";
  let description = [{
    Run after TritonGPU/control-flow lowering to the LLVM dialect.  For an
    enabled BlockPingpong compilation, replace loop-header aggregates made
    entirely of i8 values with i32 aggregates at CFG edges, and expose LDS
    stores as vectors of i32.  This prevents LLVM optimization from forming
    byte-vector PHIs and later scalarizing/repacking them in the AMDGPU
    backend.  Non-8-bit values are left untouched.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def TritonHCUAccelerateMatmul : Pass<"tritonhcu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul for HCU";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">,
    Option<"matrixInstructionSize", "matrix-instruction-size",
           "int32_t", /*default*/"0",
           "enforce matrix instruction MN size">,
    Option<"kPack", "kPack",
           "int32_t", /*default*/"1",
           "KWidth / kBase">,
    Option<"mmacLayoutForce", "mmac-layout-force",
           "int32_t", /*default*/"-1",
           "force mmac layout">,
  ];
}

def TritonHCUPrepareWaspSplitPlan
    : Pass<"tritonhcu-prepare-wasp-split-plan", "mlir::ModuleOp"> {
  let summary = "Annotate warp-specialized loops with HCU WASP split plans";
  let options = [
    Option<"numConsumerGroups", "num-consumer-groups", "int32_t",
           /*default=*/"2",
           "Number of MMA consumer groups that will receive split data.">
  ];
}

def TritonHCUConsumerPingpong
    : Pass<"tritonhcu-consumer-pingpong", "mlir::ModuleOp"> {
  let summary = "Stagger WASP MMA consumers";
  let dependentDialects = [
    "mlir::ROCDL::ROCDLDialect",
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect"
  ];
  let options = [
    Option<"disableEbarrier", "disable-ebarrier", "bool", /*default*/"false",
           "Use native abarrier admission and setprio for supported split consumers">
  ];
}

def TritonHCUMlsStreamPipeline : Pass<"tritonhcu-mls-stream-pipeline", "mlir::ModuleOp"> {
  let summary = "Pipeline MatrixLoad to shared memory async";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
  let options = [
    Option<"numStages", "num_stages", "int32_t", /*default*/"2", "Number of Pipeline stages">,
    Option<"globalPrefetch", "global_prefetch", "int32_t", /*default*/"0", "Set global prefetch stage count">,
    Option<"asyncCopySingleBuffer", "async_copy_single_buffer", "int32_t", /*default*/"1", "Use AsyncCopyGlobalToLocal">,
    Option<"useAsyncCopy", "use_async_copy", "bool", /*default*/"false",
           "Use multi-buffer MLS async copy">,
  ];
}

def TritonHCUUTCWarmup
    : Pass<"tritonhcu-utc-warmup", "mlir::ModuleOp"> {
  let summary = "Warm UTC translations for large dense HCU GEMM operands";
  let description = [{
    Independently match regular 8/16-bit GEMM-like dot reductions, prove each
    operand's positive-stride CTA tile and boundary masks, issue a guarded
    side-effecting dword request before the reduction loop, and keep its
    asynchronous destination live through the loop. Mark matched payload loads
    for the target-specific cache-swizzle stride. Unsupported loops are left
    unchanged. A and B are analyzed independently, and only operands whose
    reduction dimension has a compile-time unit stride (K-major) become
    warmup candidates. The guarded page-footprint check then decides whether
    a candidate issues a request at runtime.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::amdgpu::TritonAMDGPUDialect",
    "mlir::triton::gpu::TritonGPUDialect"
  ];
}

def TritonHCURewriteTensorDescriptorToMLS
    : Pass<"tritonhcu-rewrite-tensor-descriptor-to-mls", "mlir::ModuleOp"> {
  let summary = "Rewrite compatible tensor descriptor loads feeding dots to matrix loads";
  let description = [{
    Select proven compatible loads feeding dots in TTIR on gfx946/gfx948 when
    TRITON_HCU_ENABLE_TENSOR_DESCRIPTOR_MLS is enabled (the default).
    Leave other loads and stores for the existing descriptor-to-pointer pass.
  }];
  let options = [Option<"arch", "arch", "std::string", "std::string{}",
                        "Target architecture (empty disables rewriting)">];
  let dependentDialects = ["mlir::triton::TritonDialect"];
}

def TritonHCUMlsEncodingInsertion: Pass<"tritonhcu-mls-encoding-insertion", "mlir::ModuleOp"> {
  let summary = "Insert MlsEncoding to the matrix_load instruction";
  let dependentDialects = [
    "mlir::triton::amdgpu::TritonAMDGPUDialect",
  ];
}

def TritonHCUMlsLowering: Pass<"tritonhcu-mls-lowering", "mlir::ModuleOp"> {
  let summary = "Lower matrix_load to the matrix_load_to_local instruction";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonHCUUpdateAsyncWaitCount : Pass<"tritonhcu-update-async-wait-count", "mlir::ModuleOp"> {
  let summary = "Compute async wait count for HCU async copy and MLS";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">
  ];
}

// HCU wasp LLVM lowering.
def TritonHCUDisableEbarrier : Pass<"tritonhcu-disable-ebarrier", "mlir::ModuleOp"> {
  let summary = "Reject ebarrier operations when ebarrier generation is disabled";
  let dependentDialects = ["mlir::ROCDL::ROCDLDialect"];
}

def HCUConvertWarpSpecializeToLLVM : Pass<"triton-hcu-convert-warp-specialize-to-llvm", "mlir::ModuleOp"> {
  let summary = "lower `ttg.warp_specialize` to LLVM (HCU)";
  let constructor = "mlir::triton::createHCUConvertWarpSpecializeToLLVM(\"\", true)";
  let dependentDialects = ["mlir::LLVM::LLVMDialect", "mlir::ROCDL::ROCDLDialect", "mlir::triton::amdgpu::TritonAMDGPUDialect"];
  let options = [
    Option<"arch", "arch", "std::string", /*default*/"\"\"", "gfx target device architecture">,
    Option<"wdraEnabled", "wdra-enabled", "bool", /*default*/"true", "flag to indicate wdra is enabled">,
    Option<"disableEbarrier", "disable-ebarrier", "bool", /*default*/"false",
           "Disable ebarrier generation">,
  ];
}

def ConvertTritonHCUToLLVM : Pass<"convert-triton-hcu-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert TritonGPU to LLVM (HCU)";
  let constructor = "mlir::triton::createConvertTritonHCUToLLVMPass(\"\", true)";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::gpu::GPUDialect",
    "mlir::scf::SCFDialect",
    "mlir::LLVM::LLVMDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::ROCDL::ROCDLDialect",
  ];
  let options = [
    Option<"arch", "arch", "std::string", /*default*/"""",
           "gfx target device architecture, e.g., gfx942">,
    Option<"ftz", "ftz", "bool", /*default*/"true",
           "flush denorms for math functions">,
  ];
}

def TritonHCUScalePipeline : Pass<"tritonhcu-scale-pipeline", "mlir::ModuleOp"> {
  let summary = "Select scale load/copy strategies, " #
                "build amdg.scale_write chains, and convert tt.dot_scaled " #
                "to amdg.dot_scaled after software pipelining";
  let description = [{
    Select scale load and copy strategies and construct the data-transfer chain
    from Global memory through LDS to Scale Buffer after software pipelining.

    Handle MFMA v4 tt.dot_scaled operations with at least one scale operand.
    Materialize a missing scale operand as unit E8M0 values.

    For scale data produced by tt.load, prefer native Global-to-LDS copies
    when use_async_copy is true or both matrix operands use MLS. Otherwise,
    use Global-to-REG-to-LDS. Native copies require legal vectorization,
    alignment and masks, with BK/32 >= 4; fall back to the REG path when these
    conditions fail. Under WASP, reuse the existing producer LDS buffers and
    ready/empty protocol.

    Generate amdg.scale_write for LDS-to-Scale-Buffer transfers, preserving
    the existing producer schedule and carrying the required LDS views and
    async tokens. Convert the consuming tt.dot_scaled to amdg.dot_scaled.
    Run once after ordinary software pipelining or WASP partitioning. Physical
    Scale Buffer row allocation and hardware instruction lowering occur later.
  }];
  let options = [
    Option<"useAsyncCopy", "use_async_copy", "bool", /*default*/"false",
           "Prefer legal native Global-to-LDS scale transfers; " #
           "full MLS also prefers them when false">,
  ];
  let dependentDialects = [
    "mlir::triton::amdgpu::TritonAMDGPUDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
  ];
}
