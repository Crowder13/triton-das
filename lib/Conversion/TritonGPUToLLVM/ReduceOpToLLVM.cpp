#include "ReduceScanCommon.h"

#include <memory>
#include <tuple>
#include <utility>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/ClusterBarrierMbarAllocator.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;

namespace {
struct ReduceOpConversion
    : public ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp> {
public:
  ReduceOpConversion(LLVMTypeConverter &typeConverter,
                     const TargetInfoBase &targetInfo, PatternBenefit benefit)
      : ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp>(typeConverter,
                                                                  benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ReduceOpHelper helper(op);
    Location loc = op->getLoc();
    auto accs = unpackInputs(loc, op, adaptor, rewriter);
    unsigned axis = op.getAxis();

    auto *ctx = op.getContext();

    LinearLayout regLl = triton::gpu::toLinearLayout(helper.getSrcTy());
    // Remove broadcasting in registers as SliceLayout removes them
    regLl = regLl.removeZeroBasesAlongDim(str_attr("register"));

    // First reduce all the values along the axis within each thread.
    std::tie(regLl, accs) =
        reduceWithinThreads(op, std::move(regLl), std::move(accs), rewriter);

    // Then reduce across threads within a warp.
    std::tie(regLl, accs) =
        reduceWithinWarps(op, std::move(regLl), std::move(accs), rewriter);

    // reducedRegLaneLayout is used in the AllocationAnalysis to get the size
    // of the scratch space.
    assert(regLl ==
           ReduceOpHelper::reducedRegLaneLayout(helper.getSrcTy(), axis));

    // Combine warp partials in each output thread, avoiding a second shared
    // memory round trip when restoring the result layout. Keep the 3.9 linear
    // layout and allocation contracts.
    if (directCombineWarpPartials(op, regLl, accs, rewriter))
      return success();

    // If we still need to reduce across warps / blocks:
    // Create a temporary layout for reduction within warps.
    // By construction of tmpLl, we will iterate at most 2 times, as the maximum
    // number of warps * blocks is 64 * 16 = 32 * 32.
    // That is, they fit in 2 rounds of warp reductions.
    // Moreover, if we do two rounds, getInterWarpReductionLayout will make sure
    // that the first one does not cross CTAs.
    auto kAxis = *(regLl.getOutDimNames().begin() + axis);
    auto kBlock = StringAttr::get(ctx, "block");
    bool lastCvtCrossesCTAs = false;
    int i = 0;
    while (regLl.getOutDimSize(kAxis) != 1) {
      LinearLayout tmpLl =
          ReduceOpHelper::getInterWarpReductionLayout(regLl, axis);

      // Emit a barrier if we are reusing the shmem
      if (i > 0) {
        sync(rewriter, loc, lastCvtCrossesCTAs, op);
      }
      accs = convertLayoutValues(loc, rewriter, op, regLl, tmpLl, accs);
      lastCvtCrossesCTAs = !mlir::isCvtDimSync(regLl, tmpLl, kBlock);

      std::tie(regLl, accs) =
          reduceWithinWarps(op, std::move(tmpLl), std::move(accs), rewriter);
      ++i;
    }
    assert(i <= 2 && "expected at most 2 rounds of warp reductions");
    // Remove the axis dimension, which at this point is of size 1.
    regLl = removeStandardDim(regLl, axis);

    // Convert to output layout if we didn't fit the warp bases within zero
    // bases in the tmpLl
    if (auto resultTy =
            dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
      auto outputLayout = triton::gpu::toLinearLayout(resultTy);
      if (regLl != outputLayout) {
        // Reuse the shmem
        sync(rewriter, loc, lastCvtCrossesCTAs, op);
        accs =
            convertLayoutValues(loc, rewriter, op, regLl, outputLayout, accs);
      }
    }

    packResults(op, accs, rewriter);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;

  // Match the 3.6 policy: cheap coupled state such as argmax is combined
  // together; expensive tuple updates retain the generic lowering.
  static bool isCheapTupleCombiner(triton::ReduceOp op) {
    auto &block = op.getCombineOp().front();
    if (std::distance(block.begin(), block.end()) > 24)
      return false;
    return llvm::all_of(block, [](Operation &combine) {
      return isa<arith::AddFOp, arith::AddIOp, arith::CmpFOp, arith::CmpIOp,
                 arith::SelectOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                 arith::ConstantOp, triton::ReduceReturnOp>(combine);
    });
  }

  bool directCombineWarpPartials(triton::ReduceOp op,
                                 const LinearLayout &layout,
                                 const SmallVector<SmallVector<Value>> &accs,
                                 ConversionPatternRewriter &rewriter) const {
    if (op.getNumOperands() != 1 && !isCheapTupleCombiner(op))
      return false;
    auto *ctx = op.getContext();
    unsigned axis = op.getAxis();
    auto kWarp = str_attr("warp");
    auto kBlock = str_attr("block");
    auto outDims = llvm::to_vector(layout.getOutDimNames());
    auto bases = layout.getBases();
    // Cross-CTA reduction retains the cluster-aware generic path.
    if (layout.getInDimSize(kBlock) != 1)
      return false;
    bool crossWarp = llvm::any_of(
        bases[kWarp], [&](const auto &basis) { return basis[axis] != 0; });
    if (!crossWarp)
      return false;
    // Publish all warp partials in the 3.6 axis-contiguous scratch layout.
    // Unlike a separate convert_layout per tuple operand, this shares one
    // barrier across all operands.
    SmallVector<unsigned> shape;
    SmallVector<int64_t> tensorShape;
    for (auto dim : outDims) {
      shape.push_back(layout.getOutDimSize(dim));
      tensorShape.push_back(layout.getOutDimSize(dim));
    }
    SmallVector<unsigned> order = {axis};
    for (auto dim : triton::gpu::getOrder(op.getInputTypes()[0]))
      if (dim != axis)
        order.push_back(dim);
    unsigned elems = product<unsigned>(shape);
    unsigned bytes = 0;
    for (auto elemTy : op.getElementTypes())
      bytes += elems * std::max(8u, elemTy.getIntOrFloatBitWidth()) / 8;
    auto numScratchElems = [&](const LinearLayout &src, const LinearLayout &dst,
                               unsigned bitwidth) {
      auto vecBitwidth = triton::gpu::getVecBitwidthLdSt(src, dst, bitwidth);
      auto [dstTile, srcTile] = targetInfo.getSharedLdStTiles(vecBitwidth);
      return getNumScratchElemsSwizzledCvt(src, dst, bitwidth,
                                           targetInfo.getSharedMemoryBanks(),
                                           srcTile, dstTile);
    };
    // 3.9 sizes scratch via layout conversions. Keep its allocation contract,
    // falling back when storing all partials would require more space.
    if (bytes > ReduceOpHelper(op).getScratchSizeInBytes(numScratchElems))
      return false;
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto smemBases = getSmemBases(op, elems, rewriter, targetInfo);
    auto encoding = triton::gpu::LinearEncodingAttr::get(ctx, layout);
    auto partialTy =
        RankedTensorType::get(tensorShape, op.getElementTypes()[0], encoding);
    auto indices = emitIndices(loc, rewriter, targetInfo, layout, partialTy,
                               /*withCTAOffset=*/false);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto freeVars = layout.getFreeVariableMasks();
    Value write = b.and_(
        b.icmp_eq(b.and_(laneId, b.i32_val(freeVars.lookup(str_attr("lane")))),
                  b.i32_val(0)),
        b.icmp_eq(b.and_(warpId, b.i32_val(freeVars.lookup(kWarp))),
                  b.i32_val(0)));
    for (unsigned reg = 0; reg < accs.front().size(); ++reg) {
      auto offset = LLVM::linearize(rewriter, loc, indices[reg], shape, order);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto ptr = b.gep(smemBases[i].getType(), getElementType(op, i),
                         smemBases[i], offset);
        targetInfo.storeShared(rewriter, loc, ptr, accs[i][reg], write);
      }
    }
    sync(rewriter, loc, /*crossCTA=*/false, op);
    if (op.getNumOperands() == 1)
      directCombineAndPackResult(op, shape, order, smemBases, rewriter);
    else
      directCombineTupleAndPackResult(op, shape, order, smemBases, rewriter);
    return true;
  }

  // HCU extension: combine coupled state (e.g. argmax value/index) directly
  // from each warp in registers. Combining operands separately is invalid.
  void directCombineTupleAndPackResult(
      triton::ReduceOp op, ArrayRef<unsigned> smemShape,
      ArrayRef<unsigned> order, ArrayRef<Value> smemBases,
      ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned axis = op.getAxis();
    auto resultTy = dyn_cast<RankedTensorType>(op.getResult()[0].getType());
    SmallVector<SmallVector<Value>> resultIndices;
    if (resultTy)
      resultIndices = emitIndices(loc, rewriter, targetInfo,
                                  resultTy.getEncoding(), resultTy, true);
    else
      resultIndices.push_back({});

    SmallVector<SmallVector<Value>> values(op.getNumOperands());
    for (auto indices : resultIndices) {
      indices.insert(indices.begin() + axis, b.i32_val(0));
      if (resultTy) {
        for (unsigned d = 0; d < resultTy.getRank(); ++d) {
          unsigned scratchDim = d < axis ? d : d + 1;
          if (resultTy.getShape()[d] > smemShape[scratchDim])
            indices[scratchDim] =
                b.urem(indices[scratchDim], b.i32_val(smemShape[scratchDim]));
        }
      }
      SmallVector<Value> acc;
      for (unsigned w = 0; w < smemShape[op.getAxis()]; ++w) {
        indices[axis] = b.i32_val(w);
        auto offset = LLVM::linearize(rewriter, loc, indices, smemShape, order);
        SmallVector<Value> partial;
        for (unsigned i = 0; i < op.getNumOperands(); ++i) {
          auto elemTy = getElementType(op, i);
          auto ptr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], offset);
          partial.push_back(b.load(elemTy, ptr));
        }
        accumulate(loc, rewriter, op.getCombineOp(), acc, partial);
      }
      for (unsigned i = 0; i < op.getNumOperands(); ++i)
        values[i].push_back(acc[i]);
    }
    SmallVector<Value> results;
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto type = op.getResult()[i].getType();
      results.push_back(isa<RankedTensorType>(type)
                            ? packLLElements(loc, getTypeConverter(), values[i],
                                             rewriter, type)
                            : values[i][0]);
    }
    rewriter.replaceOp(op, results);
  }

  // HCU extension: combine per-warp partials directly into each result
  // element instead of writing the combined value back to shared memory.
  //
  // Generic cross-warp path (one more barrier and a round trip through SMEM):
  //
  //   warp partials -> SMEM -> barrier -> one warp combines -> SMEM -> barrier
  //                                                    -> all threads reload
  //
  // HCU path (all threads do the same small combine in registers):
  //
  //   warp partials -> SMEM -> barrier -> every thread loads W partials
  //                                      -> register combine -> result
  //
  // This removes the result write-back and its CTA barrier. Cheap tuples use
  // the coupled-state variant above; expensive tuples keep the generic path.
  void directCombineAndPackResult(triton::ReduceOp op,
                                  SmallVector<unsigned> smemShape,
                                  ArrayRef<unsigned> smemOrder,
                                  SmallVector<Value> &smemBases,
                                  ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto axis = op.getAxis();
    unsigned sizeInterWarps = smemShape[op.getAxis()];
    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto elemTy = getElementType(op, i);
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        auto resultLayout = resultTy.getEncoding();
        unsigned resultElems = triton::gpu::getTotalElemsPerThread(resultTy);
        auto resultIndices = emitIndices(loc, rewriter, targetInfo,
                                         resultLayout, resultTy, true);
        auto resultShape = resultTy.getShape();
        SmallVector<Value> resultVals(resultElems);
        for (size_t j = 0; j < resultElems; ++j) {
          SmallVector<Value> readIdx = resultIndices[j];
          readIdx.insert(readIdx.begin() + axis, b.i32_val(0));
          for (size_t resultIdx = 0, resultDim = resultShape.size();
               resultIdx < resultDim; ++resultIdx) {
            auto smemIdx = resultIdx < op.getAxis() ? resultIdx : resultIdx + 1;
            if (resultShape[resultIdx] > smemShape[smemIdx])
              readIdx[smemIdx] =
                  b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
          }
          SmallVector<Value> acc;
          bool vecRead = elemTy.getIntOrFloatBitWidth() >= 8 &&
                         smemOrder.front() == static_cast<unsigned>(axis) &&
                         (sizeInterWarps == 2 || sizeInterWarps == 4 ||
                          sizeInterWarps == 8);
          if (vecRead) {
            // The warp-partial axis is the fastest in the scratch layout, so
            // all partials of one result element are contiguous. Read them
            // with one vector load instead of sizeInterWarps scalar loads.
            readIdx[axis] = b.i32_val(0);
            Value readOffset =
                LLVM::linearize(rewriter, loc, readIdx, smemShape, smemOrder);
            Value readPtr =
                b.gep(smemBases[i].getType(), elemTy, smemBases[i], readOffset);
            // The scratch offset alone does not prove vector alignment.
            // For kernels, prove it from global_smem's declared alignment
            // and the allocation offset. The contiguous partial axis makes
            // each read offset a multiple of the vector width. Device
            // functions with an incoming scratch pointer stay conservative.
            unsigned alignBytes =
                std::max(1u, elemTy.getIntOrFloatBitWidth() / 8);
            auto func = op->getParentOfType<FunctionOpInterface>();
            auto module = op->getParentOfType<ModuleOp>();
            auto global = dyn_cast_or_null<LLVM::GlobalOp>(
                module.lookupSymbol("global_smem"));
            auto offset = op->getAttrOfType<IntegerAttr>("allocation.offset");
            unsigned vectorBytes = sizeInterWarps * alignBytes;
            if (func && LLVM::isKernel(func) && global && offset) {
              unsigned proven = std::min<unsigned>(
                  vectorBytes, global.getAlignment().value_or(1));
              while (proven > alignBytes && offset.getValue().urem(proven) != 0)
                proven /= 2;
              alignBytes = std::max(alignBytes, proven);
            }
            Value vec = b.load(vec_ty(elemTy, sizeInterWarps), readPtr,
                               /*alignment*/ alignBytes,
                               /*volatile*/ false, /*nonTemporal*/ false);
            for (unsigned w = 0; w < sizeInterWarps; ++w) {
              Value cur = b.extract_element(elemTy, vec, b.i32_val(w));
              accumulate(loc, rewriter, op.getCombineOp(), acc,
                         ValueRange{cur});
            }
          } else {
            for (unsigned w = 0; w < sizeInterWarps; ++w) {
              readIdx[axis] = b.i32_val(w);
              Value readOffset =
                  LLVM::linearize(rewriter, loc, readIdx, smemShape, smemOrder);
              Value readPtr = b.gep(smemBases[i].getType(), elemTy,
                                    smemBases[i], readOffset);
              Value cur = b.load(elemTy, readPtr);
              accumulate(loc, rewriter, op.getCombineOp(), acc,
                         ValueRange{cur});
            }
          }
          resultVals[j] = acc[0];
        }
        results[i] = packLLElements(loc, getTypeConverter(), resultVals,
                                    rewriter, resultTy);
      } else {
        SmallVector<Value> acc;
        for (unsigned w = 0; w < sizeInterWarps; ++w) {
          Value readPtr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], b.i32_val(w));
          Value cur = b.load(elemTy, readPtr);
          accumulate(loc, rewriter, op.getCombineOp(), acc, ValueRange{cur});
        }
        results[i] = acc[0];
      }
    }
    rewriter.replaceOp(op, results);
  }

  // Reduce values using a tree of the given arity. Arity=3 generates
  // combine(combine(a, b), c) groups that LLVM folds into ternary
  // instructions (e.g. v_maximum3_f32 on AMD).
  SmallVector<Value> treeReduce(Location loc,
                                ConversionPatternRewriter &rewriter,
                                Region &combineOp,
                                SmallVector<SmallVector<Value>> values,
                                unsigned arity) const {
    assert(!values.empty() && arity >= 2);
    while (values.size() > 1) {
      SmallVector<SmallVector<Value>> next;
      for (size_t i = 0; i < values.size(); i += arity) {
        size_t remaining = values.size() - i;
        size_t groupSize = std::min(static_cast<size_t>(arity), remaining);
        if (groupSize == 1) {
          next.push_back(std::move(values[i]));
        } else {
          SmallVector<Value> acc = std::move(values[i]);
          for (size_t j = 1; j < groupSize; ++j)
            accumulate(loc, rewriter, combineOp, acc, values[i + j]);
          next.push_back(std::move(acc));
        }
      }
      values = std::move(next);
    }
    return values.front();
  }

  void accumulate(Location loc, ConversionPatternRewriter &rewriter,
                  Region &combineOp, SmallVector<Value> &acc, ValueRange cur,
                  Value pred = {}) const {
    auto results = applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
    if (acc.size() < results.size()) {
      acc.resize(results.size());
    }
    for (unsigned i = 0; i < acc.size(); ++i) {
      acc[i] = results[i];
    }
  }

  SmallVector<SmallVector<Value>>
  unpackInputs(Location loc, triton::ReduceOp op, OpAdaptor adaptor,
               ConversionPatternRewriter &rewriter) const {
    auto operands = adaptor.getOperands();
    SmallVector<SmallVector<Value>> srcValues(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      srcValues[i] = unpackUniqueTensorElements(loc, operands[i], rewriter);
    }
    return srcValues;
  }

  void sync(ConversionPatternRewriter &rewriter, Location loc, bool crossCTA,
            Operation *sourceOp) const {
    if (crossCTA) {
      targetInfo.clusterBarrier(loc, rewriter, sourceOp);
    } else {
      targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
    }
  }

  void packVectorized(SmallVector<SmallVector<Value>> &accs,
                      ConversionPatternRewriter &rewriter) const {
    auto loc = accs.front().front().getLoc();
    for (auto &acc : accs) {
      SmallVector<Value> packedAcc;
      for (unsigned reg = 0; reg < acc.size(); reg += 2) {
        auto vector = packLLVector(loc, {acc[reg], acc[reg + 1]}, rewriter);
        packedAcc.emplace_back(std::move(vector));
      }
      acc = std::move(packedAcc);
    }
  }

  using InThreadVectorizeOpKind = ReduceOpHelper::InThreadVectorizeOpKind;

  template <typename Op>
  static Value createBinaryOp(OpBuilder &builder, Location loc, Value lhs,
                              Value rhs) {
    return Op::create(builder, loc, lhs.getType(), lhs, rhs);
  }

  Value createInThreadVectorizedCombineOp(OpBuilder &builder, Location loc,
                                          InThreadVectorizeOpKind kind,
                                          Value lhs, Value rhs) const {
    using CreateOpFn = Value (*)(OpBuilder &, Location, Value, Value);
    static const DenseMap<InThreadVectorizeOpKind, CreateOpFn> builders = {
        {InThreadVectorizeOpKind::AddF, createBinaryOp<LLVM::FAddOp>},
        {InThreadVectorizeOpKind::MulF, createBinaryOp<LLVM::FMulOp>},
        {InThreadVectorizeOpKind::MinNumF, createBinaryOp<LLVM::MinNumOp>},
        {InThreadVectorizeOpKind::MaxNumF, createBinaryOp<LLVM::MaxNumOp>},
        {InThreadVectorizeOpKind::MinimumF, createBinaryOp<LLVM::MinimumOp>},
        {InThreadVectorizeOpKind::MaximumF, createBinaryOp<LLVM::MaximumOp>},
        {InThreadVectorizeOpKind::AddI, createBinaryOp<LLVM::AddOp>},
        {InThreadVectorizeOpKind::MulI, createBinaryOp<LLVM::MulOp>},
        {InThreadVectorizeOpKind::MinSI, createBinaryOp<LLVM::SMinOp>},
        {InThreadVectorizeOpKind::MaxSI, createBinaryOp<LLVM::SMaxOp>},
        {InThreadVectorizeOpKind::MinUI, createBinaryOp<LLVM::UMinOp>},
        {InThreadVectorizeOpKind::MaxUI, createBinaryOp<LLVM::UMaxOp>},
    };
    auto createOp = builders.lookup(kind);
    if (!createOp)
      llvm::report_fatal_error("Unsupported in-thread vectorize op kind");
    return createOp(builder, loc, lhs, rhs);
  }

  std::unique_ptr<Region> createVectorCombineRegion(triton::ReduceOp op,
                                                    unsigned axisPack) const {
    auto kind = ReduceOpHelper(op).getInThreadVectorizeOpKind(
        axisPack, targetInfo.supportBitwidth16Elementwise(),
        targetInfo.supportBitwidth32Elementwise());
    if (kind == InThreadVectorizeOpKind::None)
      return nullptr;

    auto loc = op.getLoc();
    auto vecTy = vec_ty(op.getInputTypes().front().getElementType(), 2);
    auto storage = std::make_unique<Region>();
    auto *block = new Block();
    storage->push_back(block);
    Value lhs = block->addArgument(vecTy, loc);
    Value rhs = block->addArgument(vecTy, loc);

    OpBuilder builder(op.getContext());
    builder.setInsertionPointToStart(block);
    Value result =
        createInThreadVectorizedCombineOp(builder, loc, kind, lhs, rhs);
    triton::ReduceReturnOp::create(builder, loc, ValueRange{result});
    return storage;
  }

  void unpackVectorized(Location loc, SmallVector<SmallVector<Value>> &accs,
                        ConversionPatternRewriter &rewriter,
                        Region *reduction) const {
    for (auto &acc : accs) {
      SmallVector<Value> unpacked;
      for (Value val : acc) {
        auto elems = unpackLLVector(loc, val, rewriter);
        assert(elems.size() == 2 && "expected a 2-lane packed vector");
        if (reduction) {
          SmallVector<Value> cur = {elems[0]};
          accumulate(loc, rewriter, *reduction, cur, {elems[1]});
          unpacked.emplace_back(cur[0]);
        } else {
          unpacked.emplace_back(elems[0]);
          unpacked.emplace_back(elems[1]);
        }
      }
      acc = std::move(unpacked);
    }
  }

  // Reduce along the op axis for elements that are in the same thread. The
  // accumulated value is stored in accs.
  std::pair<LinearLayout, SmallVector<SmallVector<Value>>>
  reduceWithinThreads(triton::ReduceOp op, LinearLayout layout,
                      SmallVector<SmallVector<Value>> accs,
                      ConversionPatternRewriter &rewriter) const {
    auto *ctx = op.getContext();
    auto loc = op.getLoc();
    unsigned axis = op.getAxis();
    auto kReg = str_attr("register");
    auto linearAttr = triton::gpu::LinearEncodingAttr::get(ctx, layout);
    auto basesPerDim = linearAttr.basesPerDim(kReg, /*skipBroadcast=*/true);
    unsigned axisPack = basesPerDim[axis];
    if (axisPack == 1) {
      return {std::move(layout), std::move(accs)};
    }

    // Create the vectorized region if needed.
    auto vectorCombineRegion = createVectorCombineRegion(op, axisPack);
    bool vectorize = vectorCombineRegion != nullptr;

    // Bring the registers that move the axis to the front.
    auto perm = ReduceOpHelper::moveAxisBasesToFront(layout, axis, vectorize);
    if (!perm.isIdentity()) {
      layout = perm.apply(layout);
      for (auto &vals : accs) {
        vals = perm.apply(vals);
      }
    }

    // Pack the inputs into vector values.
    if (vectorize)
      packVectorized(accs, rewriter);

    // If we pack along the reduction axis, we need to process half the
    // registers.
    const auto &regBases = layout.getBases().lookup(kReg);
    bool packAlongAxis = vectorize && regBases.front()[axis] != 0;
    if (packAlongAxis)
      axisPack /= 2;

    Region &combineRegion =
        vectorCombineRegion ? *vectorCombineRegion : op.getCombineOp();

    Operation *combinerOp = vectorCombineRegion
                                ? &vectorCombineRegion->front().front()
                                : op.getSingleCombiner();
    unsigned arity =
        combinerOp ? targetInfo.getReductionTreeArity(combinerOp) : 2;

    // Perform a tree reduction
    unsigned numOperands = accs.size();
    SmallVector<SmallVector<Value>> reduced(numOperands);
    unsigned regs = accs.front().size();
    for (unsigned regBase = 0; regBase < regs; regBase += axisPack) {
      // Transpose from [opIdx][reg] into [reg][opIdx]
      SmallVector<SmallVector<Value>> vals;
      for (unsigned i = 0; i < axisPack; ++i) {
        SmallVector<Value> cur(numOperands);
        for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx) {
          cur[opIdx] = accs[opIdx][regBase + i];
        }
        vals.push_back(std::move(cur));
      }
      auto acc =
          treeReduce(loc, rewriter, combineRegion, std::move(vals), arity);
      for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx) {
        reduced[opIdx].push_back(acc[opIdx]);
      }
    }
    accs = std::move(reduced);

    // Unpack the vector values into the accumulator values.
    // Reduce one last time via the scalar combine op if we packed along the
    // axis.
    if (vectorize) {
      Region *reduceAfterUnpacking =
          packAlongAxis ? &op.getCombineOp() : nullptr;
      unpackVectorized(loc, accs, rewriter, reduceAfterUnpacking);
    }

    // Update the layout, killing the axis bases along registers.
    layout = ReduceOpHelper::zeroBasesAlongDimAndReorder(layout, axis, kReg);
    layout = layout.removeZeroBasesAlongDim(kReg);
    return {std::move(layout), std::move(accs)};
  }

  // Reduce across threads within each warp.
  std::pair<LinearLayout, SmallVector<SmallVector<Value>>>
  reduceWithinWarps(triton::ReduceOp op, LinearLayout layout,
                    SmallVector<SmallVector<Value>> accs,
                    ConversionPatternRewriter &rewriter) const {
    auto *ctx = op.getContext();
    auto kLane = str_attr("lane");
    const auto &laneBases = layout.getBases().lookup(kLane);
    unsigned reduceLaneIdMask = 0;
    unsigned broadcastLaneIdMask = 0;
    for (unsigned bit = 0; bit < laneBases.size(); ++bit) {
      if (laneBases[bit][op.getAxis()] != 0) {
        reduceLaneIdMask |= 1u << bit;
      } else if (llvm::all_of(laneBases[bit],
                              [](int32_t x) { return x == 0; })) {
        broadcastLaneIdMask |= 1u << bit;
      }
    }
    if (reduceLaneIdMask == 0) {
      return {std::move(layout), std::move(accs)};
    }

    unsigned regs = accs.front().size();
    for (unsigned reg = 0; reg < regs; ++reg) {
      SmallVector<Value> acc(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        acc[i] = accs[i][reg];
      }
      warpReduce(op, reduceLaneIdMask, broadcastLaneIdMask, acc, rewriter);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        accs[i][reg] = acc[i];
      }
    }

    layout = ReduceOpHelper::zeroBasesAlongDimAndReorder(layout, op.getAxis(),
                                                         kLane);
    return {std::move(layout), std::move(accs)};
  }

  void warpReduce(triton::ReduceOp op, unsigned reduceLaneIdMask,
                  unsigned broadcastLaneIdMask, SmallVector<Value> &acc,
                  ConversionPatternRewriter &rewriter) const {
    // No reduction to do.
    if (reduceLaneIdMask == 0)
      return;
    auto moduleOp = op->getParentOfType<ModuleOp>();
    unsigned warpSize =
        triton::gpu::TritonGPUDialect::getThreadsPerWarp(moduleOp);
    assert(reduceLaneIdMask < warpSize &&
           "expected reduce lane ID mask to be strictly less than warp size");
    // Try to use the redux op if it is supported by the target.
    if (targetInfo.warpReduce(rewriter, op.getLoc(), acc, op, reduceLaneIdMask,
                              broadcastLaneIdMask)) {
      return;
    }
    // Not that it matters a lot, but a more reasonable iteration order would be
    // from bit 0 to bit llvm::Log2_32(warpSize) - 1. Changing this breaks a ton
    // of bitwise comparisons so we stick with the legacy inverse order
    for (int bit = llvm::Log2_32(warpSize) - 1; bit >= 0; --bit) {
      unsigned mask = 1u << bit;
      if ((reduceLaneIdMask & mask) == 0)
        continue;
      SmallVector<Value> shfl(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        shfl[i] = targetInfo.shuffleXor(rewriter, op.getLoc(), acc[i], mask);
      }
      accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl);
    }
  }

  // Pack the accumulator values and replace the reduce op with the result.
  void packResults(triton::ReduceOp op, SmallVector<SmallVector<Value>> &accs,
                   ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      results[i] =
          packUniqueTensorElements(loc, getTypeConverter(), accs[i], rewriter,
                                   op.getResult()[i].getType());
    }
    rewriter.replaceOp(op, results);
  }

  SmallVector<SmallVector<Value>>
  convertLayoutValues(Location loc, ConversionPatternRewriter &rewriter,
                      triton::ReduceOp op, const LinearLayout &srcLayout,
                      const LinearLayout &dstLayout,
                      const SmallVector<SmallVector<Value>> &inVals) const {
    SmallVector<SmallVector<Value>> outVals(op.getNumOperands());
    auto *ctx = rewriter.getContext();
    SmallVector<int64_t> shape;
    for (auto dim : srcLayout.getOutDimNames()) {
      shape.push_back(srcLayout.getOutDimSize(dim));
    }
    auto srcEnc = triton::gpu::LinearEncodingAttr::get(ctx, srcLayout);
    auto dstEnc = triton::gpu::LinearEncodingAttr::get(ctx, dstLayout);
    auto baseOffsetAttr = op->getAttrOfType<IntegerAttr>("allocation.offset");
    assert(baseOffsetAttr && "expected allocation.offset on reduce op");
    int64_t baseOffset = baseOffsetAttr.getValue().getZExtValue();
    // The proper way to lower reduce would be to lower it to:
    // reduce_threads / reduce_lanes / convert_layout
    // and let AllocationAnalysis handle the shared memory allocation
    // and Membar the barriers.
    auto scratch = ReduceOpHelper(op).getScratchConfig(
        srcLayout, dstLayout,
        [&](const LinearLayout &src, const LinearLayout &dst,
            unsigned bitwidth) {
          auto vecBitwidth =
              triton::gpu::getVecBitwidthLdSt(src, dst, bitwidth);
          auto [dstTile, srcTile] = targetInfo.getSharedLdStTiles(vecBitwidth);
          return getNumScratchElemsSwizzledCvt(
              src, dst, bitwidth, targetInfo.getSharedMemoryBanks(), srcTile,
              dstTile);
        });
    auto offsetTy = IntegerType::get(ctx, 32);
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto elemTy = op.getElementTypes()[i];
      auto srcTy = RankedTensorType::get(shape, elemTy, srcEnc);
      auto dstTy = RankedTensorType::get(shape, elemTy, dstEnc);
      Value packed = packUniqueTensorElements(loc, getTypeConverter(),
                                              inVals[i], rewriter, srcTy);
      auto srcTensor =
          UnrealizedConversionCastOp::create(rewriter, loc, srcTy, packed)
              .getResult(0);
      auto cvt =
          triton::gpu::ConvertLayoutOp::create(rewriter, loc, dstTy, srcTensor);
      triton::nvidia_gpu::copyClusterBarrierMbarOffset(op, cvt);
      cvt->setAttr("allocation.offset",
                   IntegerAttr::get(offsetTy, baseOffset + scratch.offsets[i]));
      Type packedDstTy = getTypeConverter()->convertType(dstTy);
      auto packedDst = UnrealizedConversionCastOp::create(
                           rewriter, loc, packedDstTy, cvt.getResult())
                           .getResult(0);
      outVals[i] = unpackUniqueTensorElements(loc, packedDst, rewriter);
    }
    return outVals;
  }
};
} // namespace

void mlir::triton::populateReduceOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit) {
  patterns.add<ReduceOpConversion>(typeConverter, targetInfo, benefit);
}
