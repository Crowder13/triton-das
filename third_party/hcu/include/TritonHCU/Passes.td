// HCU-specific pass declarations
include "mlir/Pass/PassBase.td"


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
}

def TritonHCUMlsStreamPipeline : Pass<"tritonhcu-mls-stream-pipeline", "mlir::ModuleOp"> {
  let summary = "Pipeline MatrixLoad to shared memory async";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
  let options = [
    Option<"numStages", "num_stages", "int32_t", /*default*/"2", "Number of Pipeline stages">,
    Option<"globalPrefetch", "global_prefetch", "int32_t", /*default*/"0", "Set global prefetch stage count">,
    Option<"asyncCopySingleBuffer", "async_copy_single_buffer", "int32_t", /*default*/"1", "Use AsyncCopyGlobalToLocal">,
    Option<"useAsyncCopy", "use_async_copy", "bool", /*default*/"true",
           "Use multi-buffer MLS async copy">,
  ];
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
def HCUConvertWarpSpecializeToLLVM : Pass<"triton-hcu-convert-warp-specialize-to-llvm", "mlir::ModuleOp"> {
  let summary = "lower `ttg.warp_specialize` to LLVM (HCU)";
  let constructor = "mlir::triton::createHCUConvertWarpSpecializeToLLVM(\"\", true)";
  let dependentDialects = ["mlir::LLVM::LLVMDialect", "mlir::ROCDL::ROCDLDialect", "mlir::triton::amdgpu::TritonAMDGPUDialect"];
  let options = [
    Option<"arch", "arch", "std::string", /*default*/"\"\"", "gfx target device architecture">,
    Option<"wdraEnabled", "wdra-enabled", "bool", /*default*/"true", "flag to indicate wdra is enabled">,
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
