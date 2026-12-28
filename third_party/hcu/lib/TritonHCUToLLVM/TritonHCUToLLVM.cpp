#include "TritonHCUToLLVM/NativeScaleInfo.h"
#include "TritonHCU/Passes.h"
#include "TritonHCU/BufferLdsPipeline.h"
#include "TritonHCU/WaitCntHCUUtility.h"
#include "TritonHCU/WaspSplitPlan.h"
#include "TritonAMDGPUToLLVM/Passes.h"
#include "TritonAMDGPUToLLVM/MembarUtility.h"

#include "Analysis/AMDGPUAllocation.h"
#include "AsyncUtility.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/UniformityAnalysis.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/AMDGPU/Utils/Chipset.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Pass/Pass.h"
#include "third_party/amd/include/Analysis/AxisInfoExt.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONHCUTOLLVM
#include "TritonHCU/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;

// Forward declarations for HCU-specific lowering patterns defined in
// ElementwiseOpToLLVMHCU.cpp and DotOpToLLVMHCU.cpp.
namespace mlir::triton::HCU {
void registerHCUM0Translation(DialectRegistry &registry);
void fuseMatrixStoreDowncasts(ModuleOp mod, const AMD::TargetInfo &targetInfo);
void addLocalBarrierForScaleMemory(ModuleAllocation *allocation);
void populateFp4ToFpToLLVMPatterns(LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns,
                                  const AMD::TargetInfo &targetInfo,
                                  PatternBenefit benefit);
void populateElementwiseOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns, bool ftz,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, ModuleAllocation &allocation,
    const AMD::TargetInfo &targetInfo, PatternBenefit benefit);
void adjustModeRegister(ModuleOp mod, const AMD::TargetInfo &targetInfo);
void populateHCUDotOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                    RewritePatternSet &patterns,
                                    const NativeScaleLoweringInfo &scaleInfo,
                                    PatternBenefit benefit);
void populateDsReadMToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                   RewritePatternSet &patterns,
                                   PatternBenefit benefit);
void populateBufferLdsLocalLoadPatterns(LLVMTypeConverter &typeConverter,
                                        RewritePatternSet &patterns,
                                        const AMD::TargetInfo &targetInfo,
                                        PatternBenefit benefit);
void populateConvertLayoutOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const AMD::TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit);
} // namespace mlir::triton::HCU

namespace mlir::triton::AMD {
void annotateMlsBps(ModuleOp mod);
void populateMLSOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                 const TargetInfo &targetInfo,
                                 RewritePatternSet &patterns,
                                 ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                 PatternBenefit benefit);
} // namespace mlir::triton::AMD

namespace {

static triton::gpu::LocalLoadOp peelLocalLoad(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (auto load = dyn_cast<triton::gpu::LocalLoadOp>(def))
      return load;
    if (auto convert = dyn_cast<triton::gpu::ConvertLayoutOp>(def)) {
      value = convert.getSrc();
      continue;
    }
    break;
  }
  return {};
}

static void insertSchedBarrierBetweenABLoads(ModuleOp module) {
  if (!triton::HCU::getSchedBarrierBetweenABLoadsAttr(module))
    return;

  DenseSet<Operation *> insertedBefore;
  module.walk([&](Operation *operation) {
    auto dot = dyn_cast<triton::DotOpInterface>(operation);
    if (!dot)
      return;
    auto aLoad = peelLocalLoad(dot.getA());
    auto bLoad = peelLocalLoad(dot.getB());
    if (!aLoad || !bLoad || aLoad->getBlock() != bLoad->getBlock() ||
        !aLoad->isBeforeInBlock(bLoad))
      return;
    if (!insertedBefore.insert(bLoad).second)
      return;
    if (isa_and_nonnull<ROCDL::SchedBarrier>(bLoad->getPrevNode()))
      return;
    OpBuilder builder(bLoad);
    ROCDL::SchedBarrier::create(builder, bLoad.getLoc(),
                              ROCDL::SchedGroupMask::none);
  });
}

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<ROCDL::ROCDLDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();

    // Warp specialization is lowered later.
    addLegalOp<triton::gpu::WarpSpecializeOp>();
    addLegalOp<triton::gpu::WarpYieldOp>();
    addLegalOp<triton::gpu::WarpSpecializePartitionsOp>();
    addLegalOp<triton::gpu::WarpReturnOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<ROCDL::ROCDLDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addIllegalDialect<triton::gpu::TritonGPUDialect>();
    addIllegalDialect<triton::nvidia_gpu::TritonNvidiaGPUDialect>();
    addIllegalDialect<mlir::gpu::GPUDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
    // The warp-specialize ops are lowered later by the dedicated
    // `triton-hcu-convert-warp-specialize-to-llvm` pass (which runs after this
    // pass in the pipeline). Keep them legal here so `applyPartialConversion`
    // does not try to legalize them (and fail) before that pass runs.
    addLegalOp<triton::gpu::WarpSpecializeOp>();
    addLegalOp<triton::gpu::WarpYieldOp>();
    addLegalOp<triton::gpu::WarpSpecializePartitionsOp>();
    addLegalOp<triton::gpu::WarpReturnOp>();
  }
};

class TritonAMDGPUToLLVMTypeConverter : public TritonGPUToLLVMTypeConverter {
public:
  TritonAMDGPUToLLVMTypeConverter(MLIRContext *ctx,
                                  const LowerToLLVMOptions &options,
                                  const TargetInfoBase &targetInfo,
                                  const DataLayoutAnalysis *analysis = nullptr)
      : TritonGPUToLLVMTypeConverter(ctx, options, targetInfo, analysis) {
    addConversion([ctx](triton::gpu::MemDescType type) -> std::optional<Type> {
      if (isa<triton::amdgpu::ScaleMemorySpaceAttr>(type.getMemorySpace()))
        return IntegerType::get(ctx, 32);
      return std::nullopt;
    });
    addConversion([&](TensorDescType type) -> std::optional<Type> {
      return convertTensorDescType(type);
    });
  }

  Type convertTensorDescType(triton::TensorDescType type) {
    auto ctx = type.getContext();
    auto blockType = type.getBlockType();
    auto shape = blockType.getShape();

    // Determine the number of dwords based on tensor dimensions
    // 2D tensors: group0 (4) + group1 (8) = 12 dwords
    // 3D-5D tensors: group0 (4) + group1 (8) + group2 (4) + group3 (4) = 20
    // dwords
    int numDwords = (shape.size() > 2) ? (4 + 8 + 4 + 4) : (4 + 8);

    auto types = SmallVector<Type>(numDwords, IntegerType::get(ctx, 32));
    return LLVM::LLVMStructType::getLiteral(ctx, types);
  }
};

//===----------------------------------------------------------------------===//
// WASP partition barrier classification and HCU barrier conversion overrides
//===----------------------------------------------------------------------===//
// Distinguish user-authored barriers from compiler-inserted barriers inside
// WASP partitions across ConvertTritonHCUToLLVM:
//   1. markUserWaspBarriers(): before membar and LLVM lowering run, mark
//      pre-existing user barriers (gpu.barrier / ttg.barrier all /
//      rocdl.barrier / unmarked rocdl.s.barrier) with temporary
//      `hcu.user_barrier`.
//   2. populateHCUBarrierConversionPatterns():
//      - Lower deferred-publication `ttg.barrier` (kDropPublicationLgkmcnt) to
//        bare `rocdl.s.barrier` without local memory fences.
//      - Preserve `hcu.user_barrier` across `ttg.barrier -> fences +
//        rocdl.s.barrier` and `gpu.barrier -> rocdl.barrier` so user-authored
//        gl.thread_barrier() / tl.debug_barrier() ops stay distinct from
//        compiler-inserted barriers.
//   3. tagHCUCompilerWaspPartitionBarriers(): after applyPartialConversion,
//      strip `hcu.user_barrier` and tag all remaining (compiler-inserted)
//      barriers inside WASP partitions with `hcu.partition_barrier`.

constexpr llvm::StringLiteral kUserBarrierAttrName = "hcu.user_barrier";

template <typename OpT>
struct HCUBarrierConversion : ConvertOpToLLVMPattern<OpT> {
  using ConvertOpToLLVMPattern<OpT>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(OpT op, typename OpT::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if constexpr (std::is_same_v<OpT, triton::gpu::BarrierOp>) {
      if (op->hasAttr(triton::HCU::kDropPublicationLgkmcnt)) {
        rewriter.replaceOpWithNewOp<ROCDL::SBarrierOp>(op);
        return success();
      }
      if (!op->hasAttr(kUserBarrierAttrName))
        return failure();
      Location loc = op->getLoc();
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                            /*syncscope=*/"workgroup");
      auto bar = ROCDL::SBarrierOp::create(rewriter, loc);
      bar->setAttr(kUserBarrierAttrName, rewriter.getUnitAttr());
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                            /*syncscope=*/"workgroup");
      rewriter.eraseOp(op);
      return success();
    } else {
      static_assert(std::is_same_v<OpT, mlir::gpu::BarrierOp>);
      if (!op->hasAttr(kUserBarrierAttrName))
        return failure();
      auto bar = rewriter.replaceOpWithNewOp<ROCDL::BarrierOp>(op);
      bar->setAttr(kUserBarrierAttrName, rewriter.getUnitAttr());
      return success();
    }
  }
};

static void markUserWaspBarriers(ModuleOp mod, MLIRContext *context) {
  mod->walk([&](triton::gpu::WarpSpecializePartitionsOp partitions) {
    partitions->walk([&](Operation *op) {
      auto ttgBar = dyn_cast<triton::gpu::BarrierOp>(op);
      if (isa<mlir::gpu::BarrierOp, ROCDL::BarrierOp>(op) ||
          (ttgBar && ttgBar.getAddrSpace() == triton::gpu::AddrSpace::All) ||
          (isa<ROCDL::SBarrierOp>(op) &&
           !op->hasAttr(triton::HCU::kConsumerPingpongBarrierAttrName))) {
        op->setAttr(kUserBarrierAttrName, UnitAttr::get(context));
      }
    });
  });
}

static void populateHCUBarrierConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<HCUBarrierConversion<triton::gpu::BarrierOp>,
               HCUBarrierConversion<mlir::gpu::BarrierOp>>(typeConverter,
                                                           benefit);
}

static void tagHCUCompilerWaspPartitionBarriers(ModuleOp mod,
                                                MLIRContext *context) {
  mod->walk([&](triton::gpu::WarpSpecializePartitionsOp partitions) {
    partitions->walk([&](Operation *op) {
      if (!isa<ROCDL::BarrierOp, ROCDL::SBarrierOp>(op))
        return;
      if (op->hasAttr(kUserBarrierAttrName)) {
        op->removeAttr(kUserBarrierAttrName);
        return;
      }
      if (op->hasAttr(triton::HCU::kConsumerPingpongBarrierAttrName))
        return;
      op->setAttr(triton::HCU::kPartitionBarrierAttrName,
                  UnitAttr::get(context));
    });
  });
}

struct ConvertTritonHCUToLLVM
    : public triton::impl::ConvertTritonHCUToLLVMBase<
          ConvertTritonHCUToLLVM> {
  explicit ConvertTritonHCUToLLVM(StringRef targetArch, bool ftz) {
    this->arch = targetArch.str();
    this->ftz = ftz;
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    triton::HCU::registerHCUM0Translation(registry);
    registry
        .insert<LLVM::LLVMDialect, NVVM::NVVMDialect, mlir::ROCDL::ROCDLDialect,
                mlir::triton::amdgpu::TritonAMDGPUDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    AMD::TargetInfo targetInfo(this->arch.getValue());
    // Canonicalization has exposed equal N-split loop states. Remove their
    // duplicate register tensors once, before allocation and LLVM lowering.
    triton::HCU::planned::cleanupNSplitPipeline(mod);
    insertSchedBarrierBetweenABLoads(getOperation());
    if (targetInfo.getISAFamily() == triton::amdgpu::ISAFamily::Unknown) {
      mod.emitError("unsupported target: '") << this->arch.getValue() << "'";
      return signalPassFailure();
    }

    // Preserve FP32 inputs until matrix-store packing chooses conversion pairs.
    HCU::fuseMatrixStoreDowncasts(mod, targetInfo);

    mlir::LowerToLLVMOptions option(context);
    option.overrideIndexBitwidth(32);

    TritonAMDGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);
    TritonLLVMConversionTarget convTarget(*context);

    int numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);
    int threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);

    // Allocate shared memory and set barrier
    bool hasWarpSpecialization = false;
    bool staticWarpDispatch = true;
    mod.walk([&](triton::gpu::WarpSpecializeOp ws) {
      hasWarpSpecialization = true;
      if (targetInfo.getGPUKind() != llvm::AMDGPU::GK_GFX946 &&
          targetInfo.getGPUKind() != llvm::AMDGPU::GK_GFX948)
        staticWarpDispatch = false;
      if (!HCU::WaspTopology::get(ws.getPartitionNumWarpsAttr()))
        staticWarpDispatch = false;
      if (ws.getNumResults() ||
          !llvm::hasSingleElement(ws.getDefaultRegion().front()) ||
          !isa<triton::gpu::WarpYieldOp>(
              ws.getDefaultRegion().front().front()))
        staticWarpDispatch = false;
    });
    // Partial conversion pipelines can retain a generic default region.
    // Only static HCU dispatch can omit its generic worker-state allocation;
    // the dispatch pass validates unsupported topologies when it runs.
    staticWarpDispatch &= hasWarpSpecialization;
    auto scratchSize = [&](Operation *op) {
      if (staticWarpDispatch)
        return AMD::AMDAllocationAnalysisScratchSizeFn(op, targetInfo);
      return defaultAllocationAnalysisScratchSizeFn(op);
    };
    ModuleAllocation allocation(
        mod, scratchSize,
        staticWarpDispatch ? targetInfo.getSharedMemoryPartitionSize() : 0,
        /*allocateWarpSpecializationState=*/!staticWarpDispatch);
    if (staticWarpDispatch) {
      // The early AMD allocator reserves generic worker state. Static HCU
      // dispatch does not use that protocol. Reattach the final allocation
      // after HCU preparation, preserving real capture transfers until the
      // WASP pass can rematerialize them at LLVM level.
      SmallVector<NamedAttribute> extents;
      mod.walk([&](FunctionOpInterface func) {
        func->removeAttr("allocation.offset");
        SmallVector<Operation *> captures;
        func.walk(
            [&](triton::gpu::WarpSpecializeOp ws) { captures.push_back(ws); });
        size_t extent =
            allocation.getFuncData(func)->getSharedMemorySizeExcluding(
                captures);
        extents.emplace_back(
            StringAttr::get(context, func.getName()),
            IntegerAttr::get(IntegerType::get(context, 64), extent));
      });
      triton::gpu::attachAllocationSizeAndOffsetAttr(mod, allocation);
      mod->setAttr("hcu.wasp_non_capture_shared",
                   DictionaryAttr::get(context, extents));
    }

    markUserWaspBarriers(mod, context);

    if (targetInfo.requiresAliasInfoForAsyncOps())
      AMD::annotateLocalLoadsSyncedViaAsyncWait(mod);

    HCU::addLocalBarrierForScaleMemory(&allocation);

    ModuleMembarAnalysis membarPass(allocation,
                                    mlir::triton::AMD::membarFilter);
    membarPass.run();

    HCU::addWaitCntHCU(mod);

    auto nativeScaleInfo = HCU::analyzeNativeScaleOperands(mod);

    // Lower functions
    {
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      mlir::triton::populateFuncOpConversionPattern(
          typeConverter, funcPatterns, targetInfo, patternBenefitDefault);
      mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                            funcPatterns);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    // initSharedMemory is run before the conversion of call and ret ops,
    // because the call op has to know the shared memory base address of each
    // function
    initSharedMemory(typeConverter);

    // Convert call and ret ops
    {
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    // Resolve seq tracking before conversion mutates the CFG. Lowerings only
    // read their own operation's annotation.
    AMD::annotateMlsBps(mod);
    AMD::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);

    // Emit logics to get threadId/blockIds/linearized clusterCTAId etc. and
    // cache the values. The reason to do it here is that cluster_ctaid is
    // currently implemented via inline asm, and thus cannot be CSEed.
    // clusterCTAId will be emitted only when numCTAs is larger than 1, and
    // other values will be DCEed if not used hereafter.
    OpBuilder::InsertPoint indexInsertPoint;

    RewritePatternSet patterns(context);
    int commonBenefit = patternBenefitPrioritizeOverLLVMConversions;
    // Make benefit for AMD specific patterns higher so they apply before common
    // patterns
    int AMDBenefit = commonBenefit + 1;
    // HCU MFMA patterns take highest priority so HCU's helper (with MMAC
    // support) is used for MFMA dot ops. AMD's patterns (lower benefit)
    // handle WMMA and FMA fallback.
    int HCUBenefit = AMDBenefit + 1;
    populateHCUBarrierConversionPatterns(typeConverter, patterns,
                                         HCUBenefit + 1);
    auto populatePatterns1 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, axisInfoAnalysis, allocation,
                   benefit);
    };

    auto populatePatterns5 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, benefit);
    };

    auto populatePatterns6 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, axisInfoAnalysis, allocation,
                   targetInfo, benefit);
    };

    auto populatePatterns7 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, targetInfo, benefit);
    };

    HCU::populateConvertLayoutOpToLLVMPatterns(typeConverter, targetInfo,
                                               patterns, HCUBenefit);
    AMD::populateConvertLayoutOpToLLVMPatterns(typeConverter, targetInfo,
                                               patterns, AMDBenefit);
    mlir::triton::populateConvertLayoutOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, commonBenefit);
    HCU::populateHCUDotOpToLLVMPatterns(typeConverter, patterns, nativeScaleInfo,
                                     HCUBenefit);
    AMD::populateDotOpToLLVMPatterns(typeConverter, patterns, axisInfoAnalysis,
                                     AMDBenefit, /*restrictToMFMA=*/true);
    HCU::populateElementwiseOpToLLVMPatterns(typeConverter, patterns, ftz,
                                             axisInfoAnalysis, allocation,
                                             targetInfo, AMDBenefit);
    DataFlowSolver uniformitySolver;
    uniformitySolver.load<dataflow::DeadCodeAnalysis>();
    uniformitySolver.load<dataflow::SparseConstantPropagation>();
    AMD::loadUniformityAnalysis(uniformitySolver);
    if (failed(uniformitySolver.initializeAndRun(mod)))
      return signalPassFailure();

    AMD::populateLoadStoreOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                           axisInfoAnalysis, &uniformitySolver,
                                           AMDBenefit);
    AMD::populateMaskedOpsToLLVMPatterns(patterns, targetInfo);
    AMD::populateBarrierOpToLLVMPatterns(typeConverter, patterns, AMDBenefit);
    AMD::populateTensorPtrOpsToLLVMPatterns(typeConverter, patterns,
                                            AMDBenefit);
    int MLSBenefit = AMDBenefit + 10;
    AMD::populateMLSOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                     axisInfoAnalysis, MLSBenefit);

    populatePatterns7(mlir::triton::populateReduceOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateScanOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns5(mlir::triton::populateViewOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateHistogramOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateGatherOpToLLVMPatterns,
                      commonBenefit);

    HCU::populateDsReadMToLLVMPatterns(typeConverter, patterns,
                                        MLSBenefit + 1);
    HCU::populateBufferLdsLocalLoadPatterns(typeConverter, patterns, targetInfo,
                                            MLSBenefit + 1);
    AMD::populateMemoryOpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                        AMDBenefit);
    mlir::triton::populateMemoryOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, axisInfoAnalysis, commonBenefit);
    mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                   patterns, commonBenefit);
    mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                                targetInfo, commonBenefit);
    mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                     targetInfo, commonBenefit);
    mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, commonBenefit);
    AMD::populateSPMDOpToLLVMPattern(typeConverter, patterns, AMDBenefit);

    mlir::triton::AMD::populateTritonAMDGPUToLLVMPatterns(typeConverter,
                                                          patterns, targetInfo,
                                                          AMDBenefit);
    HCU::populateFp4ToFpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                      AMDBenefit);
    // TODO(thomas): this should probably be done in a separate step to not
    // interfere with our own lowering of arith ops. Add arith/math's patterns
    // to help convert scalar expression to LLVM.
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);

    mlir::triton::AMD::populateWarpIdOpToLLVMPattern(typeConverter, targetInfo,
                                                     patterns, commonBenefit);

    FailureOr<mlir::amdgpu::Chipset> maybeChipset =
        mlir::amdgpu::Chipset::parse(this->arch);
    if (failed(maybeChipset)) {
      emitError(UnknownLoc::get(&getContext()),
                "Invalid AMDGPU chipset name: " + this->arch);
      return signalPassFailure();
    }
    // Native lowering patterns
    mlir::populateGpuToROCDLConversionPatterns(
        typeConverter, patterns, mlir::gpu::amd::HIP, *maybeChipset);

    mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                          patterns);
    mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                               targetInfo, commonBenefit);
    mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns)))) {
      return signalPassFailure();
    }

    tagHCUCompilerWaspPartitionBarriers(mod, context);

    HCU::adjustModeRegister(mod, targetInfo);
    fixUpLoopAnnotation(mod);
  }

private:
  void initSharedMemory(LLVMTypeConverter &typeConverter) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto ctx = mod.getContext();
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));
    // Set array size 0 and external linkage indicates that we use dynamic
    // shared allocation to allow a larger shared memory size for each kernel.
    //
    // Ask for 16B alignment on global_smem because that's the largest we should
    // ever need (4xi32).
    auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);
    auto global = LLVM::GlobalOp::create(
        b, loc, arrayTy, /*isConstant=*/false, LLVM::Linkage::External,
        "global_smem", /*value=*/Attribute(), /*alignment=*/16,
        // Add ROCm support.
        static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared));
  }
};

} // namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonHCUToLLVMPass(StringRef targetArch, bool ftz) {
  return std::make_unique<ConvertTritonHCUToLLVM>(targetArch, ftz);
}

} // namespace mlir::triton
