#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "third_party/amd/include/Analysis/AxisInfoExt.h"
#include "third_party/amd/include/Analysis/RangeAnalysis.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "third_party/amd/lib/TritonAMDGPUToLLVM/Utility.h"
#include "third_party/amd/include/TritonAMDGPUToLLVM/TargetUtils.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tritonamdgpu-convert-buffer-ops"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using ::mlir::LLVM::AMD::getVectorSize;
using mlir::triton::amdgpu::TargetFeatures;

namespace ttg = mlir::triton::gpu;
namespace tt = mlir::triton;

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUCONVERTTOBUFFEROPS
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace {
constexpr StringLiteral kUTCWarmupIdAttr = "hcu.utc_warmup.id";
// ========================== HCU Utility Functions ==========================
void collectAssumptionsForFuncArgPtr(ModuleOp mod, DenseMap<Value, SetVector<Operation *>> &assumptions) {
  mod.walk([&](LLVM::AssumeOp op) {
    if (auto cmpIOp = op.getCond().getDefiningOp<arith::CmpIOp>()) {
      /*  HCU: add ConvertToBufferOp with ptr's offset are always non-negative support.
       *
       *     This is a trick method to annotate ptr's offset are always non-negative.
       *  CanonicalizeationPointersPass only propagate the ptr & ptr's user attributes, and this
       *  lead the attributes which tagged on the offsets maybe abandoned.
       *     So we need to put the assume info in ptr, not offsets.
       *     Besides, annotate_hint operations currently can only operate on op, not block arguments.
       *  and tl.assume operation is mlir & llvm native operation.
       *
       *  Eg, below code annotate all loaded offset calc from sorted_token_ids_ptr are non-negative.
       *    tl.assume(sorted_token_ids_ptr.to(tl.int64) >= 0)
       *    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
       *    .....
       *    a_ptrs = a_ptr + (offs_token[:, None]
       *
       *  The pattern in triton ir is(%arg6 is the sorted_token_ids_ptr):
       *
       *    %1 = tt.ptr_to_int %arg6 : !tt.ptr<i32> -> i64
       *    %2 = arith.cmpi sge, %1, %c0_i64 : i64
       *    llvm.intr.assume %2 : i1
       *
       *  Here we detect the pattern and add the %arg6(sorted_token_ids_ptr) to the assumption.
      **/
      bool isGe = (cmpIOp.getPredicate() == arith::CmpIPredicate::sge);
      if (isGe && cmpIOp->getOperand(0).getDefiningOp<triton::PtrToIntOp>()) {
        auto ptrToIntOp = cmpIOp->getOperand(0).getDefiningOp<triton::PtrToIntOp>();
        if (isa<BlockArgument>(ptrToIntOp->getOperand(0))
            && ptrToIntOp->getBlock()->isEntryBlock()) {
          assumptions[ptrToIntOp->getOperand(0)].insert(ptrToIntOp);
        }
      }
    }
  });
}

/// If `value` is a `ttg.warp_specialize` partition block argument, return the
/// matching explicit capture; otherwise return `value` unchanged. Walk through
/// nested captures until a non-partition value is reached.
static Value resolveThroughWarpSpecializeCaptures(Value value) {
  while (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Region *region = blockArg.getOwner()->getParent();
    auto wsOp = region->getParentOfType<ttg::WarpSpecializeOp>();
    if (!wsOp)
      break;

    bool isPartitionEntry = false;
    for (Region *part : wsOp.getPartitionRegions()) {
      if (blockArg.getOwner() == &part->front()) {
        isPartitionEntry = true;
        break;
      }
    }
    if (!isPartitionEntry)
      break;

    unsigned idx = blockArg.getArgNumber();
    ValueRange captures = wsOp.getPartitionOp().getExplicitCaptures();
    if (idx >= captures.size())
      break;
    LDBG("WS capture unwrap: partition arg #" << idx << " -> " << captures[idx]);
    value = captures[idx];
  }
  return value;
}

bool isFuncArgPtrWithNonNegativeAssumption(mlir::Value value,
  const DenseMap<Value, SetVector<Operation *>> &assumptions) {

  while (value.getDefiningOp() && isa<triton::AddPtrOp>(value.getDefiningOp())) {
    value = value.getDefiningOp<triton::AddPtrOp>().getPtr();
  }

  value = resolveThroughWarpSpecializeCaptures(value);

  if (value.getDefiningOp() || !isa<mlir::BlockArgument>(value))
    return false;

  mlir::BlockArgument blockArg = mlir::cast<mlir::BlockArgument>(value);
  auto blk = blockArg.getOwner();
  auto funcOp = dyn_cast_or_null<tt::FuncOp>(blk->getParentOp());

  if (funcOp && blk == &funcOp->getRegion(0).front()) {
    if (assumptions.contains(value))
      return true;

    // compatibility with 3.2.x to support easy gen buffer ops for triton.
    // i.e. if any ptr function argument has non-negative assumption, consider
    // this ptr as non-negative as well.
    for (Value arg : funcOp.getArguments()) {
      if (!isa<triton::PointerType>(arg.getType()))
        continue;
      if (assumptions.contains(arg))
        return true;
    }

    return false;
  }

  if (auto forOp = llvm::dyn_cast<scf::ForOp>(blk->getParentOp())) {
    if (blk == forOp.getBody()) {
      unsigned argNum = blockArg.getArgNumber();
      // scf.for body args: (iv, iter_args...)
      if (argNum == 0)
        return false;
      unsigned iterIdx = argNum - 1;
      auto initArgs = forOp.getInitArgs();
      if (iterIdx >= initArgs.size())
        return false;
      return isFuncArgPtrWithNonNegativeAssumption(initArgs[iterIdx],
                                                   assumptions);
    }
  }

  return false;
}


// Return true iff the given value v is a tensor splatting from 1 (int).
// The usefulness of this func stems from the fact than if a buffer-op's mask
// operand is a all-1-tensor, it does not need to take this operand.
bool isSplatOneConstTensor(const Value v) {
  auto constantOp = v.getDefiningOp<arith::ConstantOp>();
  if (!constantOp)
    return false;

  if (auto denseAttr =
          dyn_cast<DenseIntElementsAttr>(constantOp.getValueAttr()))
    return denseAttr.isSplat() && denseAttr.getSplatValue<APInt>().isOne();

  return false;
}

bool isByteOffsetWithin4GB(triton::AddPtrOp addPtrOp,
                           std::shared_ptr<DataFlowSolver> solver) {
  Value elemIdx = addPtrOp.getOffset();
  LDBG("Determining value-range of element-index: " << elemIdx);

  // step 1: Get the value range of the element index
  const auto *lattice =
      solver->lookupState<dataflow::IntegerValueRangeLattice>(elemIdx);
  if (!lattice) {
    // Note that it is not always able to get lattice, e.g. the element-index
    // is defined by a tt.load.
    LDBG("Cannot get lattice");
    return false;
  }

  const mlir::IntegerValueRange &vr = lattice->getValue();
  if (vr.isUninitialized() || AMD::isEmptyInitializedRange(vr.getValue())) {
    LDBG("Cannot get value range of the offset");
    return false;
  };

  const auto &smin = vr.getValue().smin();
  const auto &smax = vr.getValue().smax();

  LDBG("Element-index value-range: " << smin << " : " << smax);
  if (smin.isNegative() || smax.isNegative())
    return false;

  // step 2: Get element type and size.
  Type elemTy = getElementTypeOrSelf(addPtrOp.getType());
  while (auto ptrTy = dyn_cast<triton::PointerType>(elemTy))
    elemTy = ptrTy.getPointeeType();

  if (!elemTy || !elemTy.isIntOrFloat()) {
    LDBG("unknown element type: " << elemTy);
    return false;
  }

  // step 3: check if byte-offset is within (4GiB - 9) = -9 (num_records).
  // Sentinel is -8 so that sentinel + inst_size - 1 always exceeds
  // num_records (-9). The limit matches num_records in the resource desc.
  int64_t elemBitSz = elemTy.getIntOrFloatBitWidth();
  int64_t elemMaxIdx = smax.getSExtValue();
  int64_t byteOfst = (elemBitSz * elemMaxIdx + elemBitSz + 7) / 8;
  int64_t szLimit4GB = (int64_t{1} << 32) - 9;

  LDBG("element bit sz:" << elemBitSz << ", max byte offset:" << byteOfst
                         << ((szLimit4GB > byteOfst) ? ", in range"
                                                     : ", out of range"));

  return byteOfst <= szLimit4GB;
}

bool verifyNonNegativeByAssumption(
    Value expr,
    const DenseMap<Value, SetVector<Operation *>> &assumptions) {
  for (const auto &[assumeVal, ops] : assumptions) {
    for (Operation *op : ops) {
      if (auto cmpOp = dyn_cast<arith::CmpIOp>(op)) {
        bool isGreaterThan =
            (cmpOp.getPredicate() == arith::CmpIPredicate::sge ||
             cmpOp.getPredicate() == arith::CmpIPredicate::sgt);
        APInt cst;
        if (isGreaterThan && (cmpOp.getLhs() == expr) &&
            matchPattern(cmpOp.getRhs(), m_ConstantInt(&cst))) {
          return cst.isNonNegative();
        }
      }
    }
    if (auto blockArg = dyn_cast<BlockArgument>(assumeVal)) {
      if (blockArg.getOwner()->isEntryBlock() &&
          isa<tt::PointerType>(blockArg.getType())) {
        return true;
      }
    }
  }
  return false;
}

// Lightweight non-negativity proof used as the default convert-to-buffer-ops
// fallback. RangeAnalysis
// cannot prove the shapes that appear most often on the JIT path (joined
// if/select offsets, remsi/maxsi masks), so those kernels would silently fall
// back to generic copies and never reach buffer-to-LDS.
bool verifyNonNegativeExpr(
    Value expr, const DenseMap<Value, SetVector<Operation *>> &assumptions) {
  if (verifyNonNegativeByAssumption(expr, assumptions)) {
    LDBG("Non negative by assumption");
    return true;
  }

  if (auto blockArg = dyn_cast<BlockArgument>(expr)) {
    Block *block = blockArg.getOwner();

    if (auto forOp = dyn_cast<scf::ForOp>(block->getParentOp())) {
      if (forOp.getInductionVar() == expr) {
        LDBG("matched forOp loop args");
        Value lowerBound = forOp.getLowerBound();
        Value upperBound = forOp.getUpperBound();
        Value step = forOp.getStep();

        bool lowerBoundNonNeg = verifyNonNegativeExpr(lowerBound, assumptions);
        bool upperBoundNonNeg = verifyNonNegativeExpr(upperBound, assumptions);
        bool stepNonNeg = verifyNonNegativeExpr(step, assumptions);
        LDBG("forOp lowerBoundNonNeg:" << lowerBoundNonNeg);
        LDBG("forOp upperBoundNonNeg:" << upperBoundNonNeg);
        LDBG("forOp stepNonNeg:" << stepNonNeg);
        if (stepNonNeg) {
          return lowerBoundNonNeg;
        }
        return lowerBoundNonNeg && upperBoundNonNeg;
      }
    }
  }

  Operation *op = expr.getDefiningOp();
  if (!op)
    return false;

  return llvm::TypeSwitch<Operation *, bool>(op)
      .Case<triton::BroadcastOp>([&](auto broadcastOp) {
        return verifyNonNegativeExpr(broadcastOp.getSrc(), assumptions);
      })
      .Case<triton::ExpandDimsOp>([&](auto expandOp) {
        return verifyNonNegativeExpr(expandOp.getSrc(), assumptions);
      })
      .Case<triton::SplatOp>([&](auto splatOp) {
        return verifyNonNegativeExpr(splatOp.getSrc(), assumptions);
      })
      .Case<triton::MakeRangeOp>([&](auto makeRangeOp) {
        return makeRangeOp.getStart() >= 0 && makeRangeOp.getEnd() >= 0;
      })
      .Case<arith::ConstantIntOp>(
          [&](auto constIntOp) { return constIntOp.value() >= 0; })
      .Case<arith::ConstantOp>([&](arith::ConstantOp constOp) {
        Value val = constOp.getResult();
        DenseIntElementsAttr constVal;
        if (matchPattern(val, m_Constant(&constVal)) && constVal.isSplat())
          return constVal.getSplatValue<APInt>().isNonNegative();
        return false;
      })
      .Case<triton::GetProgramIdOp>([&](auto pidOp) { return true; })
      .Case<arith::MaxSIOp>([&](auto maxOp) {
        bool nnLhs = verifyNonNegativeExpr(maxOp.getLhs(), assumptions);
        bool nnRhs = verifyNonNegativeExpr(maxOp.getRhs(), assumptions);
        return nnLhs || nnRhs;
      })
      .Case<arith::RemSIOp>([&](auto remsiOp) {
        return verifyNonNegativeExpr(remsiOp.getLhs(), assumptions);
      })
      .Case<arith::TruncIOp, arith::ExtSIOp>([&](Operation *unaryOp) {
        return verifyNonNegativeExpr(unaryOp->getOperand(0), assumptions);
      })
      .Case<arith::AddIOp, arith::MinSIOp, arith::MulIOp, arith::DivSIOp>(
          [&](Operation *binOp) {
            bool nnLhs =
                verifyNonNegativeExpr(binOp->getOperand(0), assumptions);
            bool nnRhs =
                verifyNonNegativeExpr(binOp->getOperand(1), assumptions);
            return nnLhs && nnRhs;
          })
      // Joined offsets from TTGIR `tl.where` / Python `if` (scf.if). Both arms
      // must be non-negative - same soundness as requiring all phi
      // predecessors.
      .Case<arith::SelectOp>([&](arith::SelectOp selectOp) {
        return verifyNonNegativeExpr(selectOp.getTrueValue(), assumptions) &&
               verifyNonNegativeExpr(selectOp.getFalseValue(), assumptions);
      })
      .Case<scf::IfOp>([&](scf::IfOp ifOp) {
        // Walk the result index of `expr` through then/else yields.
        auto result = dyn_cast<OpResult>(expr);
        if (!result)
          return false;
        unsigned resIdx = result.getResultNumber();
        auto thenYield = ifOp.thenYield();
        if (!thenYield || resIdx >= thenYield.getNumOperands())
          return false;
        if (!verifyNonNegativeExpr(thenYield.getOperand(resIdx), assumptions))
          return false;
        // If without else: only then region defines the result.
        if (ifOp.getElseRegion().empty())
          return true;
        auto elseYield = ifOp.elseYield();
        if (!elseYield || resIdx >= elseYield.getNumOperands())
          return false;
        return verifyNonNegativeExpr(elseYield.getOperand(resIdx), assumptions);
      })
      .Default([&](Operation *op) {
        if (auto attr =
                op->template getAttrOfType<mlir::BoolAttr>("non-negative")) {
          if (attr.getValue())
            return true;
        }
        return false;
      });
}

bool isFuncArgWith32bitPtrRange(mlir::Value value) {
  // WASP/WDRA capture kernel pointer args into ttg.warp_specialize partitions.
  // Those partition block args do not carry tt.pointer_range; look through the
  // capture list back to the original func arg.
  value = resolveThroughWarpSpecializeCaptures(value);

  if (value.getDefiningOp())
    return false;

  mlir::BlockArgument blockArg = mlir::cast<mlir::BlockArgument>(value);
  auto blk = blockArg.getOwner();
  auto funcOp = dyn_cast_or_null<tt::FuncOp>(blk->getParentOp());

  if (funcOp && blk == &funcOp->getRegion(0).front()) {
    for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
      if (arg != value)
        continue;
      auto attr = funcOp.getArgAttrOfType<IntegerAttr>(idx, "tt.pointer_range");
      return attr && attr.getInt() <= 32;
    }
  }

  return false;
}

// Pure query: check whether the pointer can be lowered to buffer ops.
// This function must not modify IR. The actual offset truncation (i64 -> i32)
// is handled separately by truncateOffsetToI32().
bool canUseBufferOps(Value ptr,
                     const DenseMap<Value, SetVector<Operation *>> &assumptions,
                     std::shared_ptr<DataFlowSolver> solver,
                     bool analyzeSmallTensorOfst, bool useRangeAnalysis) {
  // 1. Check if the pointer is uniform: i.e., if it comes from a uniform
  // pointer(splatted) and non-uniform offset addition.
  LDBG("Buffer op checks for: " << ptr);
  auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
  if (!addPtrOp)
    return false;

  auto maybeSplatOp = addPtrOp.getPtr().getDefiningOp<triton::SplatOp>();
  if (!maybeSplatOp)
    return false;
  LDBG("Pattern matched");

  // 2. Check offset bit width. Buffer ops support i32 offsets natively;
  // i64 offsets are truncated later if proven safe.
  Value offset = addPtrOp.getOffset();
  auto ofstBit =
      cast<RankedTensorType>(offset.getType()).getElementTypeBitWidth();
  LLVM_DEBUG(llvm::dbgs() << "offset bits:" << ofstBit << "\n");

  if (ofstBit != 32 && ofstBit != 64)
    return false;

  // 3. Determine if buffer op conversion is safe via pointer_range attribute
  // or an offset-range proof.
  bool isSafe = false;
  if (!analyzeSmallTensorOfst &&
      isFuncArgWith32bitPtrRange(maybeSplatOp.getSrc())) {
    LDBG("base-ptr has tt.pointer_range=32 attribute");
    isSafe = true;
  } else if (useRangeAnalysis || ofstBit != 32) {
    // A 64-bit offset is truncated to i32 before emission, so structural
    // non-negativity alone cannot keep the buffer index in range; those still
    // need the byte-range proof.
    if (!solver)
      return false;
    isSafe = isByteOffsetWithin4GB(addPtrOp, std::move(solver));
  } else {
    isSafe = verifyNonNegativeExpr(offset, assumptions);
  }

  // Note: seeem unnecessary to check this here. current reserve this feature and need remove in future ?
  if (!isSafe &&
      isFuncArgPtrWithNonNegativeAssumption(maybeSplatOp.getSrc(), assumptions))
    isSafe = true;

  return isSafe;
}

// Buffer ops require i32 offsets. If the offset is already i32, return it
// as-is. If it is i64, insert an arith.trunci right before insertBefore.
// The caller's insertion point is saved and restored automatically.
Value truncateOffsetToI32(Value origOffset, OpBuilder &builder, Location loc,
                          Operation *insertBefore) {
  auto offsetTy = cast<RankedTensorType>(origOffset.getType());
  if (offsetTy.getElementTypeBitWidth() == 32)
    return origOffset;
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(insertBefore);
  auto i32Ty = RankedTensorType::get(offsetTy.getShape(), builder.getI32Type(),
                                     offsetTy.getEncoding());
  return arith::TruncIOp::create(builder, loc, i32Ty, origOffset);
}

// Extract stride of the blocked offset of LD/ST ops.
Value getBlockStride(Location loc, Value offset, PatternRewriter &rewriter) {
  // Buffer ops take an i32 offset; `truncateOffsetToI32` may insert
  // `arith.trunci` from i64. That op sits in front of the offset chain that
  // `getBlockStride` pattern-matches, so peel it. Any `trunci` here is from
  // that helper (same pass); checking the result is i32 matches it.
  if (auto truncOp = offset.getDefiningOp<arith::TruncIOp>()) {
    if (getElementTypeOrSelf(truncOp.getResult().getType()).isInteger(32))
      offset = truncOp.getIn();
  }
  // canonicalize pointer pass sets block stride via
  // `offset:add-broadcast-muli-splat`, backtrace that pattern to reach the
  // stride.
  if (auto maybeAdd = offset.getDefiningOp<arith::AddIOp>())
    for (auto addOpr : maybeAdd.getOperands())
      if (auto maybeBC = addOpr.getDefiningOp<tt::BroadcastOp>()) {
        auto bcSrc = maybeBC.getSrc();
        if (auto maybeMul = bcSrc.getDefiningOp<arith::MulIOp>())
          for (auto mulOpr : maybeMul.getOperands())
            if (auto maybeSplat = mulOpr.getDefiningOp<tt::SplatOp>())
              return maybeSplat.getSrc();
      }
  return nullptr;
}

// Buffer ops take Optional<I32> stride. getBlockStride walks the offset chain
// and returns the splat's scalar source, which may be i64 when the kernel uses
// i64 indices (e.g. row * stride + col with stride in i64).
static Value maybeTruncateStrideToI32(Value stride, PatternRewriter &rewriter,
                                      Location loc, Operation *insertBefore) {
  if (!stride)
    return stride;
  auto intTy = dyn_cast<IntegerType>(stride.getType());
  if (!intTy)
    return stride;
  if (intTy.getWidth() == 32)
    return stride;
  if (intTy.getWidth() == 64) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(insertBefore);
    return arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                   stride);
  }
  return stride;
}

static constexpr int64_t kCacheSwizzleWideAccessBytes = 256;
static constexpr int32_t kDefaultCacheSwizzleStrideBytes = 8192;

static unsigned getValueElementByteWidth(RankedTensorType tensorTy) {
  Type elemTy = tensorTy.getElementType();
  while (auto ptrTy = dyn_cast<triton::PointerType>(elemTy))
    elemTy = ptrTy.getPointeeType();
  return std::max(1u, elemTy.getIntOrFloatBitWidth() / 8);
}

static std::optional<int64_t> getSplatConstantInt(Value v) {
  if (auto cst = v.getDefiningOp<arith::ConstantIntOp>())
    return cst.value();
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    return getSplatConstantInt(splat.getSrc());
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<DenseIntElementsAttr>(cst.getValue()))
      if (attr.isSplat())
        return attr.getSplatValue<APInt>().getSExtValue();
  }
  return std::nullopt;
}

static std::optional<int64_t>
getUniformLaneElementStrideImpl(Value expr, llvm::DenseSet<Value> &visited) {
  if (!visited.insert(expr).second)
    return std::nullopt;

  if (Operation *op = expr.getDefiningOp()) {
    return llvm::TypeSwitch<Operation *, std::optional<int64_t>>(op)
        .Case<triton::MakeRangeOp>(
            [&](auto) { return std::optional<int64_t>(1); })
        .Case<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(
            [&](Operation *uop) {
              return getUniformLaneElementStrideImpl(uop->getOperand(0),
                                                     visited);
            })
        .Case<arith::ConstantOp, arith::ConstantIntOp, triton::GetProgramIdOp>(
            [&](auto) { return std::optional<int64_t>(0); })
        .Case<arith::AddIOp>([&](arith::AddIOp addOp) -> std::optional<int64_t> {
          auto s0 = getUniformLaneElementStrideImpl(addOp.getLhs(), visited);
          auto s1 = getUniformLaneElementStrideImpl(addOp.getRhs(), visited);
          if (!s0 || !s1)
            return std::nullopt;
          if (*s0 == 0)
            return s1;
          if (*s1 == 0)
            return s0;
          if (*s0 == *s1)
            return s0;
          return std::nullopt;
        })
        .Case<arith::MulIOp>([&](arith::MulIOp mulOp) -> std::optional<int64_t> {
          auto s0 = getUniformLaneElementStrideImpl(mulOp.getLhs(), visited);
          auto s1 = getUniformLaneElementStrideImpl(mulOp.getRhs(), visited);
          if (!s0 || !s1)
            return std::nullopt;
          if (*s0 == 0 && *s1 == 0)
            return 0;
          if (*s0 == 0) {
            if (auto k = getSplatConstantInt(mulOp.getRhs()))
              return *k * *s1;
            return std::nullopt;
          }
          if (*s1 == 0) {
            if (auto k = getSplatConstantInt(mulOp.getLhs()))
              return *k * *s0;
            return std::nullopt;
          }
          return std::nullopt;
        })
        .Case<arith::DivSIOp, arith::RemSIOp, arith::MaxSIOp, arith::MinSIOp>(
            [&](auto) -> std::optional<int64_t> { return std::nullopt; })
        .Default([&](auto) -> std::optional<int64_t> { return std::nullopt; });
  }
  return std::optional<int64_t>(0);
}

static std::optional<int64_t> getUniformLaneElementStride(Value offset) {
  llvm::DenseSet<Value> visited;
  return getUniformLaneElementStrideImpl(offset, visited);
}

static std::optional<int64_t>
getContiguousBytesPerWarp(RankedTensorType tensorTy) {
  Attribute encoding = tensorTy.getEncoding();
  if (!encoding || !isa<ttg::BlockedEncodingAttr>(encoding))
    return std::nullopt;

  SmallVector<unsigned> order = ttg::getOrder(tensorTy);
  if (order.empty())
    return std::nullopt;

  unsigned contigDim = order[0];
  auto shapePerCTA = ttg::getShapePerCTA(tensorTy);
  auto warpsPerCTA = ttg::getWarpsPerCTA(tensorTy);
  if (contigDim >= shapePerCTA.size() || contigDim >= warpsPerCTA.size())
    return std::nullopt;

  int64_t elemsPerWarp =
      shapePerCTA[contigDim] / std::max(1u, warpsPerCTA[contigDim]);
  elemsPerWarp = std::min<int64_t>(elemsPerWarp, shapePerCTA[contigDim]);
  return elemsPerWarp * getValueElementByteWidth(tensorTy);
}

static std::optional<int64_t>
getLinearContiguousAccessBytesPerWarp(RankedTensorType tensorTy,
                                      Value tensorOffset) {
  auto laneStrideElems = getUniformLaneElementStride(tensorOffset);
  if (!laneStrideElems || *laneStrideElems != 1)
    return std::nullopt;
  return getContiguousBytesPerWarp(tensorTy);
}

static Value getBlockStrideFromOffset(Value offset) {
  auto maybeAdd = offset.getDefiningOp<arith::AddIOp>();
  if (!maybeAdd)
    return nullptr;
  for (Value addOpr : maybeAdd.getOperands()) {
    auto maybeBC = addOpr.getDefiningOp<tt::BroadcastOp>();
    if (!maybeBC)
      continue;
    Value bcSrc = maybeBC.getSrc();
    auto maybeMul = bcSrc.getDefiningOp<arith::MulIOp>();
    if (!maybeMul)
      continue;
    for (Value mulOpr : maybeMul.getOperands()) {
      if (auto maybeSplat = mulOpr.getDefiningOp<tt::SplatOp>())
        return maybeSplat.getSrc();
    }
  }
  return nullptr;
}

static Value strideElementsToBytes(Location loc, Value strideElems,
                                   unsigned elemBytes,
                                   PatternRewriter &rewriter) {
  if (elemBytes == 1)
    return strideElems;
  Value elemBytesVal =
      arith::ConstantIntOp::create(rewriter, loc, elemBytes, 32);
  return arith::MulIOp::create(rewriter, loc, strideElems, elemBytesVal);
}

static std::optional<int64_t>
getMatrixRowPitchBytes(RankedTensorType ptrTensorTy, Value tensorOffset) {
  unsigned elemBytes = getValueElementByteWidth(ptrTensorTy);
  if (Value strideElems = getBlockStrideFromOffset(tensorOffset)) {
    if (auto cst = strideElems.getDefiningOp<arith::ConstantIntOp>())
      return cst.value() * elemBytes;
  }
  return std::nullopt;
}

static Value makeNormalizedCacheSwizzleStride(Location loc, int64_t strideBytes,
                                              int64_t minRowPitchBytes,
                                              PatternRewriter &rewriter) {
  int64_t normalized = AMD::normalizeCacheSwizzleStrideBytes(
      strideBytes, minRowPitchBytes);
  if (normalized <= 0) {
    LDBG("Skip cache swizzle: cannot encode stride bytes=" << strideBytes
         << " minRowPitch=" << minRowPitchBytes);
    return nullptr;
  }
  return arith::ConstantIntOp::create(rewriter, loc, normalized, 32);
}

static Value resolveCacheSwizzleStride(Location loc, RankedTensorType ptrTensorTy,
                                       Value tensorOffset,
                                       PatternRewriter &rewriter,
                                       bool bufferCacheSwizzleEnabled) {
  if (!bufferCacheSwizzleEnabled)
    return nullptr;

  int64_t minRowPitchBytes = 0;
  if (auto rowPitch = getMatrixRowPitchBytes(ptrTensorTy, tensorOffset))
    minRowPitchBytes = *rowPitch;

  if (auto bytesPerWarp =
          getLinearContiguousAccessBytesPerWarp(ptrTensorTy, tensorOffset)) {
    if (*bytesPerWarp >= kCacheSwizzleWideAccessBytes) {
      LDBG("Skip cache swizzle: linear contiguous bytes per warp = "
           << *bytesPerWarp);
      return nullptr;
    }
  }

  unsigned elemBytes = getValueElementByteWidth(ptrTensorTy);
  if (Value strideElems = getBlockStrideFromOffset(tensorOffset)) {
    if (auto cst = strideElems.getDefiningOp<arith::ConstantIntOp>()) {
      int64_t strideBytes = cst.value() * elemBytes;
      LDBG("Inferred cache swizzle stride bytes: " << strideBytes
           << " rowPitch=" << minRowPitchBytes);
      return makeNormalizedCacheSwizzleStride(loc, strideBytes, minRowPitchBytes,
                                            rewriter);
    }
    return strideElementsToBytes(loc, strideElems, elemBytes, rewriter);
  }

  LDBG("Using default cache swizzle stride bytes: "
       << kDefaultCacheSwizzleStrideBytes
       << " rowPitch=" << minRowPitchBytes);
  return makeNormalizedCacheSwizzleStride(loc, kDefaultCacheSwizzleStrideBytes,
                                          minRowPitchBytes, rewriter);
}

// A payload load tagged by the HCU UTC warmup pass must use the target's
// cache-swizzle stride instead of the per-shape normalized stride, matching
// the base/offset relationship the warmup request already primed.
static bool hasUTCWarmupRequest(Operation *op) {
  auto warmupId = op->getAttrOfType<IntegerAttr>(kUTCWarmupIdAttr);
  if (!warmupId)
    return false;

  ModuleOp module = op->getParentOfType<ModuleOp>();
  bool requestExists = false;
  module.walk([&](Operation *candidate) {
    auto candidateId = candidate->getAttrOfType<IntegerAttr>(kUTCWarmupIdAttr);
    if (!candidateId || candidateId.getInt() != warmupId.getInt())
      return;
    if (isa<triton::amdgpu::UTCWarmupOp>(candidate))
      requestExists = true;
  });
  return requestExists;
}

/// Insert `tt.assert` before each `amdgpu.buffer_{load,store}` so that the
/// buffer instruction's element offset tensor encodes a byte offset in
/// [0, 2^32-9] for active lanes (same field lowered to raw.ptr.buffer.* and
/// compared against num_records). Scalar chunks folded into the resource base
/// by pointer canonicalization are not added back here.
static void emitBufferOpOffsetAssert(PatternRewriter &rewriter, Location loc,
                                     Value tensorOffset, Type valueTy,
                                     Value maskOrNull) {
  auto offTy = cast<RankedTensorType>(tensorOffset.getType());
  Value offsets = tensorOffset;
  Type valueElemTy = getElementTypeOrSelf(valueTy);
  const unsigned valueElemNBits =
      std::max(8u, valueElemTy.getIntOrFloatBitWidth());
  const int64_t elementByteWidth = valueElemNBits / 8;

  auto i64TensorTy = RankedTensorType::get(
      offTy.getShape(), rewriter.getI64Type(), offTy.getEncoding());
  Value offI64 = arith::ExtSIOp::create(rewriter, loc, i64TensorTy, offsets);

  Value strideVal = arith::ConstantOp::create(
      rewriter, loc, i64TensorTy,
      DenseElementsAttr::get(i64TensorTy,
                             rewriter.getI64IntegerAttr(elementByteWidth)));
  Value byteOff = arith::MulIOp::create(rewriter, loc, offI64, strideVal);

  const int64_t kMaxByteOff = (int64_t{1} << 32) - 9;
  Value limitVal = arith::ConstantOp::create(
      rewriter, loc, i64TensorTy,
      DenseElementsAttr::get(i64TensorTy,
                             rewriter.getI64IntegerAttr(kMaxByteOff)));
  Value withinLimit = arith::CmpIOp::create(
      rewriter, loc, arith::CmpIPredicate::sle, byteOff, limitVal);

  Value zeroOff = arith::ConstantOp::create(
      rewriter, loc, offTy, DenseElementsAttr::get(offTy, rewriter.getI32IntegerAttr(0)));
  Value nonNeg = arith::CmpIOp::create(
      rewriter, loc, arith::CmpIPredicate::sge, offsets, zeroOff);

  Value boundsOk = arith::AndIOp::create(rewriter, loc, nonNeg, withinLimit);

  Value assertCond = boundsOk;
  if (maskOrNull) {
    auto maskTy = cast<RankedTensorType>(maskOrNull.getType());
    Value splatFalse = arith::ConstantOp::create(
        rewriter, loc, maskTy, DenseElementsAttr::get(maskTy, rewriter.getBoolAttr(false)));
    Value maskOff = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::eq, maskOrNull, splatFalse);
    assertCond = arith::OrIOp::create(rewriter, loc, maskOff, boundsOk);
  }

  triton::AssertOp::create(
      rewriter, loc, assertCond,
      rewriter.getStringAttr(
          "triton amdgpu buffer op: element_offset * elem_size must be in "
          "[0, 2^32-9] bytes"));
}

// /*-----------------AtomicCAS-------------------*/

struct ConvertTritonAtomicCASOpToBufferAtomicCAS
    : public mlir::OpRewritePattern<triton::AtomicCASOp> {
  using OpRewritePattern::OpRewritePattern;

  ConvertTritonAtomicCASOpToBufferAtomicCAS(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      ModuleAxisInfoAnalysis &axisAnalysisPass,
      std::shared_ptr<DataFlowSolver> solver, bool analyzeSmallTensorOfst_,
      bool useRangeAnalysis_, bool emitBufferOpsOffsetAssert_)
      : mlir::OpRewritePattern<triton::AtomicCASOp>(context),
        assumptions(assumptions), axisAnalysisPass(axisAnalysisPass),
        solver(std::move(solver)),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_),
        useRangeAnalysis(useRangeAnalysis_),
        emitBufferOpsOffsetAssert(emitBufferOpsOffsetAssert_) {}

  mlir::LogicalResult
  matchAndRewrite(triton::AtomicCASOp op,
                  PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getPtr();
    auto sem = op.getSem();
    auto scope = op.getScope();

    if (!canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst,
                       useRangeAnalysis)) {
      return rewriter.notifyMatchFailure(op, "canUseBufferOps check failed");
    }

    switch (scope) {
    case MemSyncScope::GPU:
    case MemSyncScope::CTA:
      break;
    default:
      return rewriter.notifyMatchFailure(op, "CAS with unsupported scope");
    }
    LDBG("CAS supported scope");

    switch (sem) {
    case MemSemantic::RELAXED:
    case MemSemantic::RELEASE:
    case MemSemantic::ACQUIRE:
    case MemSemantic::ACQUIRE_RELEASE:
      break;
    default:
      return rewriter.notifyMatchFailure(
          op, "CAS with unsupported memory ordering");
    }

    // Buffer atomic CAS only supports i32/i64
    auto checkType = getElementTypeOrSelf(op.getVal());
    bool isSupportedType = checkType.isInteger(32) || checkType.isInteger(64);
    if (!isSupportedType) {
      return rewriter.notifyMatchFailure(op, "AtomicCAS with unsupported type");
    }
    LDBG("AtomicCAS supported type");

    // All checks passed; now safe to modify IR.
    auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
    Value tensorPtr = addPtrOp.getPtr();
    Value offset = addPtrOp.getOffset();
    Value tensorOffset =
        truncateOffsetToI32(offset, rewriter, op->getLoc(), op);
    auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
    Value basePtr = splatOp.getSrc();

    // Buffer atomics support 32 and 64-bit operations, so inputs must be at
    // least 32-bits. Otherwise, fall back to the existing path for atomics
    auto opValueType = op.getVal().getType();
    auto opBitWidth = 0;
    if (auto tensorType = dyn_cast<RankedTensorType>(opValueType)) {
      auto elemBitWidth = tensorType.getElementTypeBitWidth();
      opBitWidth =
          getVectorSize(basePtr, tensorOffset, axisAnalysisPass) * elemBitWidth;
    } else {
      opBitWidth = opValueType.getIntOrFloatBitWidth();
    }

    if (opBitWidth < 32) {
      return rewriter.notifyMatchFailure(
          op, "BufferAtomicCAS requires opBitWidth >= 32");
    }
    if (emitBufferOpsOffsetAssert)
      emitBufferOpOffsetAssert(rewriter, op->getLoc(), tensorOffset,
                               op.getVal().getType(), Value());
    Value blockStride = maybeTruncateStrideToI32(
        getBlockStride(op->getLoc(), tensorOffset, rewriter), rewriter,
        op->getLoc(), op);
    rewriter.replaceOpWithNewOp<triton::amdgpu::BufferAtomicCASOp>(
        op, op.getVal().getType(), basePtr, tensorOffset, op.getCmp(),
        op.getVal(), blockStride, sem, scope);
    return success();
  }

private:
  // Assumptions collected through the function
  const DenseMap<Value, SetVector<Operation *>> &assumptions;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
  std::shared_ptr<DataFlowSolver> solver;
  bool analyzeSmallTensorOfst;
  bool useRangeAnalysis;
  bool emitBufferOpsOffsetAssert;
};

struct ConvertTritonAtomicRMWOpToBufferAtomicRMW
    : public mlir::OpRewritePattern<triton::AtomicRMWOp> {
  using OpRewritePattern::OpRewritePattern;

  ConvertTritonAtomicRMWOpToBufferAtomicRMW(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      ModuleAxisInfoAnalysis &axisAnalysisPass,
      std::shared_ptr<DataFlowSolver> solver,
      const TargetFeatures &targetFeatures, bool analyzeSmallTensorOfst_,
      bool useRangeAnalysis_, bool emitBufferOpsOffsetAssert_)
      : mlir::OpRewritePattern<triton::AtomicRMWOp>(context),
        assumptions(assumptions), axisAnalysisPass(axisAnalysisPass),
        solver(std::move(solver)), targetFeatures(targetFeatures),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_),
        useRangeAnalysis(useRangeAnalysis_),
        emitBufferOpsOffsetAssert(emitBufferOpsOffsetAssert_) {}

  mlir::LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op,
                  PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getPtr();
    auto atomicRmwOp = op.getAtomicRmwOp();
    auto sem = op.getSem();
    auto scope = op.getScope();

    // In addition to the `canUserBufferOps` check, we should ensure that
    // 1. Perform the canUserBufferOps check
    if (!canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst,
                       useRangeAnalysis)) {
      return rewriter.notifyMatchFailure(op, "canUseBufferOps check failed");
    }

    // 2. Check the scope. We support GPU and CTA for now (SYSTEM scope is not
    // supported yet)
    switch (scope) {
    case MemSyncScope::GPU:
    case MemSyncScope::CTA:
      break;
    default:
      return rewriter.notifyMatchFailure(op, "RMW with unsupported scope");
    }
    LDBG("RMW supported scope");

    // 3. Check the memory ordering.
    //    TODO: support monotonic
    switch (sem) {
    case MemSemantic::RELAXED:
    case MemSemantic::RELEASE:
    case MemSemantic::ACQUIRE:
    case MemSemantic::ACQUIRE_RELEASE:
      break;
    default:
      return rewriter.notifyMatchFailure(
          op, "RMW with unsupported memory ordering");
    }

    // 4. Buffer atomic RMW does not support FP8 ops
    //    easier to just check what we support
    auto checkType = getElementTypeOrSelf(op.getVal());
    bool isSupportedType = checkType.isF16() || checkType.isBF16() ||
                           checkType.isF32() || checkType.isF64() ||
                           checkType.isInteger(32) || checkType.isInteger(64);
    if (!isSupportedType) {
      return rewriter.notifyMatchFailure(op, "RMW with unsupported type");
    }
    LDBG("RMW supported type");

    if (atomicRmwOp == RMWOp::FADD &&
        !targetFeatures.supportsBufferAtomicFadd(checkType)) {
      return rewriter.notifyMatchFailure(
          op, "RMW FADD unsupported for this type on target");
    }
    LDBG("RMW FADD supported type");

    if (atomicRmwOp == RMWOp::MAX || atomicRmwOp == RMWOp::MIN) {
      if (checkType.isInteger()) {
        return rewriter.notifyMatchFailure(
            op, "signed integer min/max RMW operations use generic atomic "
                "lowering");
      }
      if (!targetFeatures.supportsBufferAtomicFMinMax(checkType)) {
        return rewriter.notifyMatchFailure(
            op, "no native buffer atomic supports this floating-point min/max "
                "target/type combination");
      }
      LDBG("RMW floating-point min/max supported type");
    }

    auto vecSize = getVectorSize(ptr, axisAnalysisPass);
    if (auto mask = op.getMask()) {
      vecSize = std::min(vecSize, axisAnalysisPass.getMaskAlignment(mask));
    }
    // f16/bf16 dtypes could only be efficiently calculated using instructions
    // that pack 2 elements (e.g. @llvm.amdgcn.raw.buffer.atomic.fadd.v2f16)
    if (vecSize % 2 != 0 && (checkType.isF16() || checkType.isBF16())) {
      return rewriter.notifyMatchFailure(
          op, "RMW float 16 dtypes must be aligned by 2");
    }
    LDBG("RMW passed alignment check");

    // 5. Check if the RMWOp is supported
    switch (atomicRmwOp) {
    case RMWOp::AND:
    case RMWOp::OR:
    case RMWOp::XOR:
    case RMWOp::ADD:
    case RMWOp::FADD:
    case RMWOp::UMAX:
    case RMWOp::UMIN:
    case RMWOp::XCHG:
    case RMWOp::MAX:
    case RMWOp::MIN:
      break;
    default:
      auto rmwOpStr = stringifyRMWOp(atomicRmwOp).str();
      return rewriter.notifyMatchFailure(op, "RMW with unsupported op: " +
                                                 rmwOpStr);
    }
    LDBG("RMW supported Op");

    // 6. Buffer atomics support 32 and 64-bit operations, so inputs must be at
    //    least 32-bits. Otherwise, fall back to the existing path for atomics
    auto opValueType = op.getVal().getType();
    auto opBitWidth = 0;
    if (auto tensorType = dyn_cast<RankedTensorType>(opValueType)) {
      // We can't just compute the opBitWidth using the numElements *
      // elemBitWidth here. In cases such as tensor<2xf16...>, if the elements
      // are contiguous we can emit the buffer op. Otherwise, the buffer ops
      // lowering will try to emit individual (unsupported) f16/bf16 ops.
      auto elemBitWidth = tensorType.getElementTypeBitWidth();
      opBitWidth = vecSize * elemBitWidth;
    } else {
      opBitWidth = opValueType.getIntOrFloatBitWidth();
    }

    if (opBitWidth < 32) {
      return rewriter.notifyMatchFailure(op, "RMW requires opBitWidth >= 32");
    }

    // All checks passed; now safe to modify IR.
    auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
    Value tensorPtr = addPtrOp.getPtr();
    Value offset = addPtrOp.getOffset();
    Value tensorOffset =
        truncateOffsetToI32(offset, rewriter, op->getLoc(), op);
    auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
    Value basePtr = splatOp.getSrc();

    Value maybeMask{};
    if (op.getMask() && !isSplatOneConstTensor(op.getMask()))
      maybeMask = op.getMask();
    if (emitBufferOpsOffsetAssert)
      emitBufferOpOffsetAssert(rewriter, op->getLoc(), tensorOffset,
                               op.getVal().getType(), maybeMask);
    Value blockStride = maybeTruncateStrideToI32(
        getBlockStride(op->getLoc(), tensorOffset, rewriter), rewriter,
        op->getLoc(), op);
    rewriter.replaceOpWithNewOp<triton::amdgpu::BufferAtomicRMWOp>(
        op, op.getVal().getType(), atomicRmwOp, basePtr, tensorOffset,
        op.getVal(), blockStride, sem, scope, maybeMask);

    return success();
  }

private:
  // Assumptions collected through the function
  DenseMap<Value, SetVector<Operation *>> assumptions;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
  std::shared_ptr<DataFlowSolver> solver;
  TargetFeatures targetFeatures;
  bool analyzeSmallTensorOfst;
  bool useRangeAnalysis;
  bool emitBufferOpsOffsetAssert;
};

template <typename SourceOp>
  requires llvm::is_one_of<SourceOp, triton::LoadOp,
                           triton::gpu::AsyncCopyGlobalToLocalOp>::value
struct ConvertTritonLoadToBufferLoad : public mlir::OpRewritePattern<SourceOp> {
  using OpRewritePattern<SourceOp>::OpRewritePattern;

  ConvertTritonLoadToBufferLoad(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      ModuleAxisInfoAnalysis &axisAnalysisPass,
      std::shared_ptr<DataFlowSolver> solver, bool analyzeSmallTensorOfst_,
      bool useRangeAnalysis_, bool emitBufferOpsOffsetAssert_,
      bool bufferCacheSwizzleEnabled_, bool archSupportsCacheSwizzle_)
      : mlir::OpRewritePattern<SourceOp>(context), assumptions(assumptions),
        axisAnalysisPass(axisAnalysisPass), solver(std::move(solver)),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_),
        useRangeAnalysis(useRangeAnalysis_),
        emitBufferOpsOffsetAssert(emitBufferOpsOffsetAssert_),
        bufferCacheSwizzleEnabled(bufferCacheSwizzleEnabled_),
        archSupportsCacheSwizzle(archSupportsCacheSwizzle_) {}

  mlir::LogicalResult
  matchAndRewrite(SourceOp op, PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getOperand(0);

    if (toDodgeBug(op)) {
      LDBG("To dodge a llc bug arising from f32 load fed to tt.dot " << op);
      return rewriter.notifyMatchFailure(op, "Failed to convert LoadOp");
    }

    if (canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst,
                       useRangeAnalysis)) {
      auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
      Value tensorPtr = addPtrOp.getPtr();
      Value tensorOffset =
        truncateOffsetToI32(addPtrOp.getOffset(), rewriter, op->getLoc(), op);
      auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
      Value basePtr = splatOp.getSrc();
      Value maybeOther{};
      if (op.getOther() && !isZeroConst(op.getOther()))
        maybeOther = op.getOther();
      Value maybeMask{};
      if (op.getMask() && !isSplatOneConstTensor(op.getMask()))
        maybeMask = op.getMask();
      Value blockStride = maybeTruncateStrideToI32(
        getBlockStride(op->getLoc(), tensorOffset, rewriter), rewriter,
        op->getLoc(), op);
      if constexpr (std::is_same_v<SourceOp, triton::LoadOp>) {
        // On targets where the buffer descriptor stride field is repurposed to
        // carry the cache-swizzle config, only emit it when the swizzle
        // heuristic produced a usable value; the real row pitch would be
        // misinterpreted as a swizzle mode. Everywhere else the stride field
        // keeps its upstream meaning, so preserve it.
        if (archSupportsCacheSwizzle) {
          auto ptrTensorTy = cast<RankedTensorType>(ptr.getType());
          if (hasUTCWarmupRequest(op)) {
            auto targetArch =
                getAMDArch(op->template getParentOfType<ModuleOp>());
            if (!targetArch || !AMD::supportsBufferCacheSwizzle(*targetArch))
              return rewriter.notifyMatchFailure(
                  op, "UTC warmup payload requires a supported target arch");
            int32_t targetBytes =
                AMD::supports32KiBCacheSwizzle(*targetArch) ? 32768 : 8192;
            blockStride = maybeTruncateStrideToI32(
                arith::ConstantIntOp::create(rewriter, op->getLoc(),
                                             targetBytes, 32),
                rewriter, op->getLoc(), op);
          } else {
            blockStride = resolveCacheSwizzleStride(
                op->getLoc(), ptrTensorTy, tensorOffset, rewriter,
                bufferCacheSwizzleEnabled);
          }
        }
      }

      if (emitBufferOpsOffsetAssert) {
        if constexpr (std::is_same_v<SourceOp, triton::LoadOp>) {
          emitBufferOpOffsetAssert(rewriter, op->getLoc(), tensorOffset,
                                   op.getType(), maybeMask);
        }
      }

      auto bufferLoadOp = [&]() {
        if constexpr (std::is_same_v<SourceOp, triton::LoadOp>) {
          unsigned contig = getVectorSize(ptr, axisAnalysisPass);
          if (maybeMask)
            contig = std::min<unsigned>(
                contig, axisAnalysisPass.getMaskAlignment(maybeMask));
          return triton::amdgpu::BufferLoadOp::create(
              rewriter, op->getLoc(), op.getType(), basePtr, tensorOffset,
              blockStride, op.getCachePolicyAttr(), maybeMask, maybeOther,
              contig);
        } else {
          return triton::amdgpu::BufferLoadToLocalOp::create(
              rewriter, op->getLoc(), op.getType(), op.getResult(), basePtr,
              tensorOffset, maybeMask, maybeOther, blockStride,
              op.getCachePolicyAttr(), op.getContiguity());
        }
      }();

      assert(bufferLoadOp);

      rewriter.replaceOp(op, bufferLoadOp);
      return success();
    }

    LDBG("Failed to convert: " << op);
    return rewriter.notifyMatchFailure(op, "Failed to convert LoadOp");
  }

private:
  // Currently, we need to dodge a LLC bug arising from f32 load fed to
  // tt.dot.
  mutable llvm::SmallMapVector<tt::FuncOp, std::optional<bool>, 2> hasDotOpMap;
  bool toDodgeBug(SourceOp ld) const {
    auto ty = getElementTypeOrSelf(ld.getResult());
    if (!ty.isF32())
      return false;

    auto func = ld->template getParentOfType<tt::FuncOp>();
    if (!func)
      return true;

    bool mayHaveDot = false;
    if (auto iter = hasDotOpMap.find(func); iter != hasDotOpMap.end()) {
      mayHaveDot = iter->second.value();
    } else {
      mayHaveDot = false;
      func.walk([&](tt::DotOp dot) { mayHaveDot = true; });
      hasDotOpMap.insert(std::make_pair(func, std::optional<bool>(mayHaveDot)));
    }
    return mayHaveDot;
  }

  // Assumptions collected through the function
  DenseMap<Value, SetVector<Operation *>> assumptions;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
  std::shared_ptr<DataFlowSolver> solver;
  bool analyzeSmallTensorOfst;
  bool useRangeAnalysis;
  bool emitBufferOpsOffsetAssert;
  bool bufferCacheSwizzleEnabled;
  bool archSupportsCacheSwizzle;
};

struct ConvertTritonStoreToBufferStore
    : public mlir::OpRewritePattern<triton::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  ConvertTritonStoreToBufferStore(
      mlir::MLIRContext *context,
      DenseMap<Value, SetVector<Operation *>> &assumptions,
      ModuleAxisInfoAnalysis &axisAnalysisPass,
      std::shared_ptr<DataFlowSolver> solver, bool analyzeSmallTensorOfst_,
      bool useRangeAnalysis_, bool emitBufferOpsOffsetAssert_,
      bool bufferCacheSwizzleEnabled_)
      : mlir::OpRewritePattern<triton::StoreOp>(context),
        assumptions(assumptions), axisAnalysisPass(axisAnalysisPass),
        solver(std::move(solver)),
        analyzeSmallTensorOfst(analyzeSmallTensorOfst_),
        useRangeAnalysis(useRangeAnalysis_),
        emitBufferOpsOffsetAssert(emitBufferOpsOffsetAssert_),
        bufferCacheSwizzleEnabled(bufferCacheSwizzleEnabled_) {}

  mlir::LogicalResult
  matchAndRewrite(triton::StoreOp op,
                  PatternRewriter &rewriter) const override {
    LDBG("Try to convert: " << op);
    Value ptr = op.getPtr();

    if (canUseBufferOps(ptr, assumptions, solver, analyzeSmallTensorOfst,
                       useRangeAnalysis)) {
      auto addPtrOp = ptr.getDefiningOp<triton::AddPtrOp>();
      Value tensorPtr = addPtrOp.getPtr();
      Value tensorOffset =
        truncateOffsetToI32(addPtrOp.getOffset(), rewriter, op->getLoc(), op);
      auto splatOp = tensorPtr.getDefiningOp<triton::SplatOp>();
      Value basePtr = splatOp.getSrc();
      Value maybeMask{};
      if (op.getMask() && !isSplatOneConstTensor(op.getMask()))
        maybeMask = op.getMask();
      auto ptrTensorTy = cast<RankedTensorType>(ptr.getType());
      Value blockStride = resolveCacheSwizzleStride(
          op->getLoc(), ptrTensorTy, tensorOffset, rewriter,
          bufferCacheSwizzleEnabled);
      if (emitBufferOpsOffsetAssert)
        emitBufferOpOffsetAssert(rewriter, op->getLoc(), tensorOffset,
                                 op.getValue().getType(), maybeMask);
      unsigned contig = getVectorSize(ptr, axisAnalysisPass);
      if (maybeMask)
        contig = std::min<unsigned>(
            contig, axisAnalysisPass.getMaskAlignment(maybeMask));
      rewriter.replaceOpWithNewOp<triton::amdgpu::BufferStoreOp>(
          op, op.getValue(), basePtr, tensorOffset, blockStride,
          op.getCachePolicyAttr(), maybeMask, contig);
      return success();
    }
    LDBG("Failed to convert: " << op);
    return rewriter.notifyMatchFailure(op, "Failed to convert StoreOp");
  }

private:
  // Assumptions collected through the function
  DenseMap<Value, SetVector<Operation *>> assumptions;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
  std::shared_ptr<DataFlowSolver> solver;
  bool analyzeSmallTensorOfst;
  bool useRangeAnalysis;
  bool emitBufferOpsOffsetAssert;
  bool bufferCacheSwizzleEnabled;
};

} // anonymous namespace

struct TritonAMDGPUConvertToBufferOpsPass
    : impl::TritonAMDGPUConvertToBufferOpsBase<
          TritonAMDGPUConvertToBufferOpsPass> {
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    ModuleOp mod = getOperation();
    TargetFeatures targetFeatures{llvm::StringRef(gfxArch)};

    // Collect assumptions in the function (cheap; used by the assume /
    // non-negative fallback path)
    DenseMap<Value, SetVector<Operation *>> assumptions =
        AMD::TritonIntegerRangeAnalysis::collectAssumptions(getOperation());
    collectAssumptionsForFuncArgPtr(mod, assumptions);

    // The data-flow solver is only needed for the byte-range proof: either
    // RangeAnalysis was requested, or the module still has 64-bit offsets that
    // are truncated to i32 before emission.
    bool needsRangeAnalysis = this->useRangeAnalysis;
    if (!needsRangeAnalysis) {
      mod.walk([&](triton::AddPtrOp addPtrOp) {
        auto offTy =
            dyn_cast<RankedTensorType>(addPtrOp.getOffset().getType());
        if (offTy && offTy.getElementTypeBitWidth() == 64)
          needsRangeAnalysis = true;
      });
    }

    std::shared_ptr<DataFlowSolver> solver;
    if (needsRangeAnalysis) {
      solver = createDataFlowSolver();
      AMD::TritonIntegerRangeAnalysis *rangeAnalysis =
          solver->load<AMD::TritonIntegerRangeAnalysis>(
              assumptions, &getAnalysis<DominanceInfo>());
      AMD::initializeFuncOps(mod, rangeAnalysis);
      if (failed(solver->initializeAndRun(getOperation())))
        return signalPassFailure();
    }

    AMD::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
    // Resolve the target arch: the explicit pass option wins, otherwise fall
    // back to the `ttg.target` module attribute. 3.6 did the same via
    // getAMDArch(mod); without the fallback the cache-swizzle heuristics are
    // dead for any caller that only sets the module attribute (e.g. lit tests).
    std::optional<llvm::StringRef> moduleArch = getAMDArch(mod);
    llvm::StringRef resolvedArch =
        !gfxArch.empty() ? llvm::StringRef(gfxArch)
                         : (moduleArch ? *moduleArch : llvm::StringRef());
    const bool archSupportsCacheSwizzle =
        AMD::supportsBufferCacheSwizzle(resolvedArch);
    const bool bufferCacheSwizzleEnabled =
        this->bufferCacheSwizzle && archSupportsCacheSwizzle;
    patterns.add<ConvertTritonLoadToBufferLoad<tt::LoadOp>>(
        context, assumptions, axisInfoAnalysis, solver,
        this->analyzeSmallTensorOfst, this->useRangeAnalysis,
        this->emitBufferOpsOffsetAssert, bufferCacheSwizzleEnabled,
        archSupportsCacheSwizzle);
    patterns.add<ConvertTritonStoreToBufferStore>(
        context, assumptions, axisInfoAnalysis, solver,
        this->analyzeSmallTensorOfst, this->useRangeAnalysis,
        this->emitBufferOpsOffsetAssert, bufferCacheSwizzleEnabled);
    if (targetFeatures.supportsBufferLoadToLocal()) {
      patterns
          .add<ConvertTritonLoadToBufferLoad<ttg::AsyncCopyGlobalToLocalOp>>(
              context, assumptions, axisInfoAnalysis, solver,
              this->analyzeSmallTensorOfst, this->useRangeAnalysis,
              this->emitBufferOpsOffsetAssert,
              /*bufferCacheSwizzleEnabled=*/false,
              /*archSupportsCacheSwizzle=*/false);
    }

    if (this->allowBufferAtomics && targetFeatures.supportsBufferAtomicRMW())
      patterns.add<ConvertTritonAtomicRMWOpToBufferAtomicRMW>(
          context, assumptions, axisInfoAnalysis, solver, targetFeatures,
          this->analyzeSmallTensorOfst, this->useRangeAnalysis,
          this->emitBufferOpsOffsetAssert);
    patterns.add<ConvertTritonAtomicCASOpToBufferAtomicCAS>(
        context, assumptions, axisInfoAnalysis, solver,
        this->analyzeSmallTensorOfst, this->useRangeAnalysis,
        this->emitBufferOpsOffsetAssert);

    if (applyPatternsGreedily(mod, std::move(patterns)).failed())
      signalPassFailure();
  }
};


} // namespace mlir
