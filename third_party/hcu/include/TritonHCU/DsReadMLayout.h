#ifndef TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCU_DSREADMLAYOUT_H_
#define TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCU_DSREADMLAYOUT_H_

#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::triton::HCU {

inline bool isDsReadMEnabled() {
  // Keep ds_read_m enabled by default.  The environment variable is only a
  // debugging escape hatch: 0/false/off disables the optimization.
  std::string value = tools::getStrEnv("TRITON_HCU_ENABLE_DS_READ_M");
  if (value.empty())
    return true;
  if (auto enabled = tools::isEnvValueBool(value))
    return *enabled;
  return true;
}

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
    return DsReadMLayoutSpec{/*elementBitWidth=*/16,
                             /*kPerTile=*/16,
                             /*kWidth=*/4,
                             /*vec=*/8,
                             /*perPhase=*/2,
                             /*panelMaxPhase=*/2,
                             /*flatMaxPhase=*/2};
  if (elementBitWidth == 8)
    return DsReadMLayoutSpec{/*elementBitWidth=*/8,
                             /*kPerTile=*/32,
                             /*kWidth=*/8,
                             /*vec=*/16,
                             /*perPhase=*/1,
                             /*panelMaxPhase=*/2,
                             /*flatMaxPhase=*/4};
  if (elementBitWidth == 32)
    return DsReadMLayoutSpec{/*elementBitWidth=*/32,
                             /*kPerTile=*/8,
                             /*kWidth=*/2,
                             /*vec=*/4,
                             /*perPhase=*/1,
                             /*panelMaxPhase=*/1,
                             /*flatMaxPhase=*/1};
  return std::nullopt;
}

// Flat N-major swizzle phases span 16 N elements each; b8's N XOR must stay
// inside one physical N32 panel, hence the blockN/16 cap.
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

// B8's 64-bank phase contains sixteen lanes with the same lane bit 0.
// K bits [2:0] already select bank bits [5:3]; use K bit 3 for the
// otherwise missing bank bit 2 (the N16 group). Reusing K bit 0, as on
// 32 banks, maps two distinct words to each bank. B16 needs no change.
inline unsigned getDsReadMPanelPerPhase(const DsReadMLayoutSpec &spec,
                                        unsigned ldsBanks) {
  return spec.elementBitWidth == 8 && ldsBanks == 64 ? 8 : spec.perPhase;
}

// Logical B remains [BK, BN].  Physically, LDS is ordered as
// [BN/32 panels][BK rows][32 columns].  Each N32 panel therefore has the row
// stride expected by ds_read_m.  The K basis carries the XOR used by the
// matching matrix-read address formula:
//   b16: vec=8,  perPhase=2, maxPhase=2
//   b8:  vec=16, perPhase=1 (32 banks) or 8 (64 banks), maxPhase=2
// Limiting b8 to two phases is intentional: its N XOR must stay inside one
// physical N32 panel.  Its panel bases additionally XOR panel-id bits [1:0]
// into K bits [1:0], rotating N-contiguous vector stores across all 32 LDS
// banks without padding; the matching read address reverses this skew.
// A 64-bank B8 phase services 16 lanes (256 bytes), rather than the 8 lanes
// of a 32-bank phase. Its N XOR uses getDsReadMPanelPerPhase accordingly.
inline gpu::SharedLinearEncodingAttr
getDsReadMPanelEncoding(MLIRContext *context, int64_t blockK, int64_t blockN,
                        unsigned elementBitWidth, unsigned ldsBanks = 32) {
  auto spec = getDsReadMLayoutSpec(elementBitWidth);
  assert(spec && isDsReadMPanelShape(blockK, blockN, *spec) &&
         "invalid ds_read_m panel shape or element type");

  unsigned perPhase = getDsReadMPanelPerPhase(*spec, ldsBanks);
  StringAttr offset = StringAttr::get(context, "offset");
  StringAttr block = StringAttr::get(context, "block");
  SmallVector<StringAttr> outDims = standardOutDimNames(context, 2);
  std::vector<std::vector<int32_t>> bases;
  for (int32_t n = 1; n < 32; n *= 2)
    bases.push_back({0, n});
  for (int32_t k = 1; k < blockK; k *= 2)
    bases.push_back(
        {k, static_cast<int32_t>(spec->vec *
                                 ((k / perPhase) % spec->panelMaxPhase))});
  for (int32_t panelN = 32; panelN < blockN; panelN *= 2) {
    // Consecutive N16 vectors are written by consecutive lanes, so the first
    // four N32 panels would otherwise start on the same eight LDS banks.  For
    // b8, XOR the two low panel-id bits into the physical K row.  This rotates
    // those panel bases by 0/32/64/96 bytes without padding or changing the
    // logical [BK, BN] tensor.  Include the matching N swizzle component so
    // the existing logical-K phase remains unchanged after inversion.
    int32_t panelK = 0;
    if (elementBitWidth == 8 && panelN < 128)
      panelK = panelN / 32;
    int32_t panelCoord =
        panelN + static_cast<int32_t>(
                     spec->vec * ((panelK / perPhase) % spec->panelMaxPhase));
    bases.push_back({panelK, panelCoord});
  }

  LinearLayout layout({{offset, std::move(bases)}, {block, {}}}, outDims);
  return gpu::SharedLinearEncodingAttr::get(context, layout,
                                             /*layoutAlignment=*/16);
}

// Recognize both address contracts explicitly: existing 32-bank TTGIR stays
// readable on every target, and the selected contract determines lowering.
inline std::optional<unsigned>
getDsReadMPanelPerPhase(gpu::SharedLinearEncodingAttr encoding, int64_t blockK,
                        int64_t blockN, unsigned elementBitWidth) {
  auto spec = getDsReadMLayoutSpec(elementBitWidth);
  if (!encoding || !spec || !isDsReadMPanelShape(blockK, blockN, *spec))
    return std::nullopt;
  for (unsigned banks : {32u, 64u})
    if (encoding == getDsReadMPanelEncoding(encoding.getContext(), blockK,
                                            blockN, elementBitWidth, banks))
      return getDsReadMPanelPerPhase(*spec, banks);
  return std::nullopt;
}

inline bool isDsReadMPanelEncoding(gpu::SharedLinearEncodingAttr encoding,
                                   int64_t blockK, int64_t blockN,
                                   unsigned elementBitWidth) {
  return getDsReadMPanelPerPhase(encoding, blockK, blockN, elementBitWidth)
      .has_value();
}

// Canonical flat N-major staging for the [BK, BN] tile (lds[k*BN + n]); the
// flat read addressing in DsReadM.cpp decodes this layout. f32 (b32) B has
// no panel form; AccelerateHCUMatmul materializes this encoding.
inline gpu::SwizzledSharedEncodingAttr
getDsReadMFlatEncoding(MLIRContext *context, const DsReadMLayoutSpec &spec,
                       int64_t blockN, gpu::CGAEncodingAttr ctaLayout) {
  assert(blockN >= 32 && blockN % 32 == 0 && "invalid ds_read_m flat blockN");
  return gpu::SwizzledSharedEncodingAttr::get(
      context, spec.vec, spec.perPhase, getDsReadMFlatMaxPhase(spec, blockN),
      /*order=*/{1, 0}, ctaLayout);
}

// Recognize the exact rank-2 physical LDS contract rather than the source-level
// GEMM spelling. A multi-buffer pipeline adds a leading allocation dimension;
// its memdesc_index view restores this exact [BK, BN] tile and encoding.
inline bool isDsReadMPanelMemDesc(gpu::MemDescType memDesc) {
  if (!memDesc || !memDesc.getElementType().isIntOrFloat())
    return false;
  auto encoding =
      dyn_cast<gpu::SharedLinearEncodingAttr>(memDesc.getEncoding());
  ArrayRef<int64_t> tileShape = memDesc.getShape();
  if (!encoding || tileShape.size() != 2 ||
      memDesc.getAllocShape().take_back(2) != tileShape)
    return false;
  return isDsReadMPanelEncoding(
      encoding, tileShape[0], tileShape[1],
      memDesc.getElementType().getIntOrFloatBitWidth());
}

} // namespace mlir::triton::HCU

#endif
