#ifndef TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCU_DSREADMLAYOUT_H_
#define TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCU_DSREADMLAYOUT_H_

#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::triton::HCU {

struct DsReadMLayoutSpec {
  unsigned elementBitWidth;
  unsigned kPerTile;
  unsigned kWidth;
  unsigned vec;
  unsigned perPhase;
  unsigned panelMaxPhase;
  unsigned flatMaxPhase;
};

inline std::optional<DsReadMLayoutSpec>
getDsReadMLayoutSpec(unsigned elementBitWidth) {
  if (elementBitWidth == 16)
    return DsReadMLayoutSpec{16, 16, 4, 8, 2, 2, 2};
  if (elementBitWidth == 8)
    return DsReadMLayoutSpec{8, 32, 8, 16, 1, 2, 4};
  if (elementBitWidth == 32)
    return DsReadMLayoutSpec{32, 8, 2, 4, 1, 1, 1};
  return std::nullopt;
}

inline int64_t getDsReadMFlatMaxPhase(const DsReadMLayoutSpec &spec,
                                      int64_t blockN) {
  return std::min<int64_t>(spec.flatMaxPhase, blockN / 16);
}

inline bool isDsReadMTileShape(int64_t blockK, int64_t blockN,
                               const DsReadMLayoutSpec &spec) {
  return blockK >= spec.kPerTile && blockK % spec.kPerTile == 0 &&
         blockN >= 32 && blockN % 32 == 0;
}

inline bool isDsReadMPanelShape(int64_t blockK, int64_t blockN,
                               const DsReadMLayoutSpec &spec) {
  return isDsReadMTileShape(blockK, blockN, spec) &&
         llvm::isPowerOf2_64(blockK) && llvm::isPowerOf2_64(blockN);
}

inline gpu::SharedLinearEncodingAttr
getDsReadMPanelEncoding(MLIRContext *context, int64_t blockK, int64_t blockN,
                        unsigned elementBitWidth) {
  auto spec = getDsReadMLayoutSpec(elementBitWidth);
  assert(spec && isDsReadMPanelShape(blockK, blockN, *spec) &&
         "invalid ds_read_m panel shape or element type");

  StringAttr offset = StringAttr::get(context, "offset");
  StringAttr block = StringAttr::get(context, "block");
  SmallVector<StringAttr> outDims = standardOutDimNames(context, 2);
  std::vector<std::vector<int32_t>> bases;
  for (int32_t n = 1; n < 32; n *= 2)
    bases.push_back({0, n});
  for (int32_t k = 1; k < blockK; k *= 2)
    bases.push_back(
        {k, static_cast<int32_t>(spec->vec *
                                 ((k / spec->perPhase) %
                                  spec->panelMaxPhase))});
  for (int32_t panelN = 32; panelN < blockN; panelN *= 2) {
    int32_t panelK =
        elementBitWidth == 8 && panelN < 128 ? panelN / 32 : 0;
    int32_t panelCoord =
        panelN + static_cast<int32_t>(
                     spec->vec * ((panelK / spec->perPhase) %
                                  spec->panelMaxPhase));
    bases.push_back({panelK, panelCoord});
  }

  LinearLayout layout({{offset, std::move(bases)}, {block, {}}}, outDims);
  return gpu::SharedLinearEncodingAttr::get(context, layout,
                                             /*layoutAlignment=*/16);
}

inline bool isDsReadMPanelEncoding(gpu::SharedLinearEncodingAttr encoding,
                                   int64_t blockK, int64_t blockN,
                                   unsigned elementBitWidth) {
  auto spec = getDsReadMLayoutSpec(elementBitWidth);
  return encoding && spec && isDsReadMPanelShape(blockK, blockN, *spec) &&
         encoding == getDsReadMPanelEncoding(encoding.getContext(), blockK,
                                             blockN, elementBitWidth);
}

inline gpu::SwizzledSharedEncodingAttr
getDsReadMFlatEncoding(MLIRContext *context, const DsReadMLayoutSpec &spec,
                       int64_t blockN, gpu::CGAEncodingAttr ctaLayout) {
  assert(blockN >= 32 && blockN % 32 == 0 &&
         "invalid ds_read_m flat blockN");
  return gpu::SwizzledSharedEncodingAttr::get(
      context, spec.vec, spec.perPhase, getDsReadMFlatMaxPhase(spec, blockN),
      /*order=*/{1, 0}, ctaLayout);
}

} // namespace mlir::triton::HCU

#endif
