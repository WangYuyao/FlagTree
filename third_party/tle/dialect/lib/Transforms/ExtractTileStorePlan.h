// Register-only tile selection. No MLIR dependency: the planner can be tested
// independently from the LLVM lowering and GPU instruction selection.
#ifndef TRITON_NVIDIA_EXTRACT_TILE_STORE_PLAN_H
#define TRITON_NVIDIA_EXTRACT_TILE_STORE_PLAN_H

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::triton::NVIDIA::detail {
using TileCoord = std::array<int32_t, 2>;
using TileShape = std::array<int64_t, 2>;

struct TileSelectionPlan {
  // Register bases retained in the tile, in their original order.
  std::vector<unsigned> keptRegisterBits;
  // sourceRegs[k][j]: source register for tile register j. A static plan has
  // just one row; a dynamic plan has one row per row-major tile index.
  std::vector<std::vector<unsigned>> sourceRegs;
};

inline TileCoord applyRegisterBases(const std::vector<TileCoord> &bases,
                                    unsigned reg) {
  TileCoord out{0, 0};
  for (unsigned bit = 0; bit < bases.size(); ++bit)
    if (reg & (1u << bit))
      for (unsigned d = 0; d < 2; ++d)
        out[d] ^= bases[bit][d];
  return out;
}

inline unsigned depositRegisterBits(unsigned value,
                                    const std::vector<unsigned> &bits) {
  unsigned out = 0;
  for (unsigned i = 0; i < bits.size(); ++i)
    out |= ((value >> i) & 1u) << bits[i];
  return out;
}

inline std::optional<TileSelectionPlan> buildTileSelectionPlan(
    TileShape srcShape, TileShape tileShape,
    const std::vector<TileCoord> &registerBases,
    const std::vector<TileCoord> &laneBases,
    const std::vector<TileCoord> &warpBases,
    std::optional<uint32_t> staticIndex, unsigned maxDynamicTiles = 8) {
  auto powerOfTwo = [](int64_t x) { return x > 0 && (x & (x - 1)) == 0; };
  for (unsigned d = 0; d < 2; ++d)
    if (!powerOfTwo(srcShape[d]) || !powerOfTwo(tileShape[d]) ||
        srcShape[d] > (int64_t{1} << 30) || tileShape[d] > srcShape[d])
      return std::nullopt;
  // Bound compile-time enumeration, not a hardware limit.
  if (registerBases.size() > 12)
    return std::nullopt;

  // Reject duplicate ownership or incomplete source layouts. Encode the two
  // coordinate components into disjoint bits and check GF(2) independence.
  std::array<uint64_t, 64> pivots{};
  unsigned basisCount = 0;
  for (const auto *group : {&registerBases, &laneBases, &warpBases}) {
    for (const TileCoord &basis : *group) {
      for (unsigned d = 0; d < 2; ++d)
        if (basis[d] < 0 || basis[d] >= srcShape[d])
          return std::nullopt;
      uint64_t word = (uint64_t(uint32_t(basis[0])) << 32) |
                      uint32_t(basis[1]);
      bool independent = false;
      for (int bit = 63; bit >= 0; --bit) {
        if (!(word & (uint64_t{1} << bit)))
          continue;
        if (pivots[bit]) {
          word ^= pivots[bit];
        } else {
          pivots[bit] = word;
          independent = true;
          break;
        }
      }
      if (!independent)
        return std::nullopt;
      ++basisCount;
    }
  }
  if (basisCount >= 63 || (uint64_t{1} << basisCount) !=
                              uint64_t(srcShape[0]) * srcShape[1])
    return std::nullopt;

  // Lane/warp ownership must be unchanged. Reject slices whose origin would
  // require selecting different lanes or warps (rather than registers).
  for (const auto *group : {&laneBases, &warpBases})
    for (const TileCoord &basis : *group)
      for (unsigned d = 0; d < 2; ++d)
        if (basis[d] >= tileShape[d])
          return std::nullopt;

  TileSelectionPlan plan;
  std::vector<unsigned> originBits;
  for (unsigned bit = 0; bit < registerBases.size(); ++bit) {
    bool hasInside = false, hasOutside = false;
    for (unsigned d = 0; d < 2; ++d) {
      uint32_t lowMask = uint32_t(tileShape[d] - 1);
      hasInside |= (uint32_t(registerBases[bit][d]) & lowMask) != 0;
      hasOutside |= (uint32_t(registerBases[bit][d]) & ~lowMask) != 0;
    }
    // Conservative: do not solve a mixed inside/origin register basis.
    if (hasInside == hasOutside)
      return std::nullopt;
    (hasInside ? plan.keptRegisterBits : originBits).push_back(bit);
  }

  uint64_t gridN = srcShape[1] / tileShape[1];
  uint64_t numTiles = (srcShape[0] / tileShape[0]) * gridN;
  if ((uint64_t{1} << originBits.size()) != numTiles ||
      (staticIndex && *staticIndex >= numTiles) ||
      (!staticIndex && numTiles > maxDynamicTiles))
    return std::nullopt;

  unsigned rows = staticIndex ? 1 : unsigned(numTiles);
  unsigned tileRegs = 1u << plan.keptRegisterBits.size();
  for (unsigned row = 0; row < rows; ++row) {
    uint64_t tileIndex = staticIndex ? *staticIndex : row;
    TileCoord origin{int32_t((tileIndex / gridN) * tileShape[0]),
                     int32_t((tileIndex % gridN) * tileShape[1])};
    std::optional<unsigned> originReg;
    for (unsigned selector = 0; selector < numTiles; ++selector) {
      unsigned reg = depositRegisterBits(selector, originBits);
      if (applyRegisterBases(registerBases, reg) == origin) {
        originReg = reg;
        break;
      }
    }
    if (!originReg)
      return std::nullopt;
    std::vector<unsigned> selected;
    selected.reserve(tileRegs);
    for (unsigned j = 0; j < tileRegs; ++j)
      selected.push_back(*originReg |
                        depositRegisterBits(j, plan.keptRegisterBits));
    plan.sourceRegs.push_back(std::move(selected));
  }
  return plan;
}
} // namespace mlir::triton::NVIDIA::detail
#endif
