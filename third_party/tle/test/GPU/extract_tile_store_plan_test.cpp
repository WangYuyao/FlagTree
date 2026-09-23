// Standalone test of the production planner (no MLIR/GPU required).
// g++ -std=c++17 -O2 -Wall -Wextra -Werror -I third_party/nvidia/lib/TritonNVIDIAGPUToLLVM this_file.cpp -o /tmp/plan_test
#include "../../dialect/lib/Transforms/ExtractTileStorePlan.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>

using namespace mlir::triton::NVIDIA::detail;
static const std::vector<TileCoord> lanes{{0, 2}, {0, 4}, {1, 0}, {2, 0}, {4, 0}};
static const std::vector<TileCoord> warps{{16, 0}, {32, 0}};
static const std::vector<TileCoord> regs{{0, 1}, {8, 0}, {0, 8}, {0, 16},
                                       {0, 32}, {0, 64}, {0, 128}};
static uint64_t checked = 0;

static TileCoord coordinate(const std::vector<TileCoord> &r, unsigned reg,
                            unsigned lane, unsigned warp) {
  auto a = applyRegisterBases(r, reg);
  auto b = applyRegisterBases(lanes, lane);
  auto c = applyRegisterBases(warps, warp);
  return {a[0] ^ b[0] ^ c[0], a[1] ^ b[1] ^ c[1]};
}

static void verifySelection(const std::vector<TileCoord> &r, TileShape source,
                            TileShape tile, std::optional<uint32_t> index,
                            unsigned cap = 8) {
  auto plan = buildTileSelectionPlan(source, tile, r, lanes, warps, index, cap);
  assert(plan);
  std::vector<TileCoord> tileRegs;
  for (auto bit : plan->keptRegisterBits)
    tileRegs.push_back(r[bit]);
  for (unsigned k = 0; k < plan->sourceRegs.size(); ++k) {
    auto idx = index ? *index : k;
    auto gridN = source[1] / tile[1];
    TileCoord origin{int32_t((idx / gridN) * tile[0]),
                     int32_t((idx % gridN) * tile[1])};
    std::vector<unsigned> coverage(tile[0] * tile[1], 0);
    for (unsigned w = 0; w < 4; ++w)
      for (unsigned l = 0; l < 32; ++l)
        for (unsigned j = 0; j < plan->sourceRegs[k].size(); ++j) {
          auto actual = coordinate(r, plan->sourceRegs[k][j], l, w);
          auto local = coordinate(tileRegs, j, l, w);
          assert(actual[0] == origin[0] + local[0]);
          assert(actual[1] == origin[1] + local[1]);
          assert(local[0] < tile[0] && local[1] < tile[1]);
          ++coverage[local[0] * tile[1] + local[1]];
          ++checked;
        }
    for (auto count : coverage)
      assert(count == 1);
  }
}

// Independently emulate m8n8.x1.b16 address/data ownership. A complete tile
// contains several such matrices per warp. Validate all 8 source slices and
// 3 reused destination slots, with both plain and XOR-swizzled destinations.
static void verifyStores(bool swizzled) {
  auto plan = buildTileSelectionPlan({64, 256}, {64, 32}, regs, lanes, warps,
                                     std::nullopt);
  assert(plan && plan->sourceRegs[0].size() == 16);
  auto physical = [&](unsigned row, unsigned col) {
    return row * 32 + (swizzled ? col ^ ((row % 4) * 8) : col);
  };
  constexpr unsigned slotSize = 64 * 32;
  constexpr int sentinel = -1;
  for (unsigned k = 0; k < 8; ++k) {
    std::vector<int> memory(3 * slotSize + 2, sentinel);
    unsigned base = 1 + (k % 3) * slotSize;
    for (unsigned w = 0; w < 4; ++w) {
      for (unsigned matrix = 0; matrix < 8; ++matrix) {
        unsigned startRow = w * 16 + (matrix & 1) * 8;
        unsigned startCol = (matrix >> 1) * 8;
        unsigned rowAddresses[8];
        for (unsigned addrLane = 0; addrLane < 8; ++addrLane)
          rowAddresses[addrLane] = base + physical(startRow + addrLane, startCol);
        for (unsigned l = 0; l < 32; ++l)
          for (unsigned h = 0; h < 2; ++h) {
            auto src = coordinate(regs, plan->sourceRegs[k][2 * matrix + h], l, w);
            unsigned dst = rowAddresses[l / 4] + 2 * (l % 4) + h;
            assert(memory[dst] == sentinel);
            memory[dst] = src[0] * 256 + src[1];
          }
      }
    }
    for (unsigned m = 0; m < 64; ++m)
      for (unsigned n = 0; n < 32; ++n)
        assert(memory[base + physical(m, n)] == int(m * 256 + 32 * k + n));
    for (unsigned i = 0; i < memory.size(); ++i)
      if (i < base || i >= base + slotSize)
        assert(memory[i] == sentinel);
  }
}

int main() {
  for (unsigned n : {8, 16, 32, 64, 128, 256}) {
    unsigned count = 256 / n;
    for (unsigned k = 0; k < count; ++k)
      verifySelection(regs, {64, 256}, {64, n}, k);
    if (count <= 8)
      verifySelection(regs, {64, 256}, {64, n}, std::nullopt);
  }
  // M and N tile origins, not just a contiguous flattening of source storage.
  auto tallRegs = regs;
  tallRegs.push_back({64, 0});
  for (unsigned k = 0; k < 16; ++k)
    verifySelection(tallRegs, {128, 256}, {64, 32}, k);
  verifySelection(tallRegs, {128, 256}, {64, 32}, std::nullopt, 16);

  // Register order must not be assumed to follow contiguous tile slices.
  std::mt19937 rng(42);
  for (unsigned trial = 0; trial < 40; ++trial) {
    auto permuted = regs;
    std::shuffle(permuted.begin(), permuted.end(), rng);
    verifySelection(permuted, {64, 256}, {64, 32}, std::nullopt);
  }
  verifyStores(false);
  verifyStores(true);

  // Conservative fallback cases.
  assert(!buildTileSelectionPlan({64, 256}, {16, 32}, regs, lanes, warps, 0));
  assert(!buildTileSelectionPlan({64, 256}, {64, 4}, regs, lanes, warps, 0));
  assert(!buildTileSelectionPlan({64, 256}, {64, 24}, regs, lanes, warps, 0));
  assert(!buildTileSelectionPlan({64, 256}, {64, 32}, regs, lanes, warps, 8));
  assert(!buildTileSelectionPlan({64, 256}, {64, 16}, regs, lanes, warps,
                                 std::nullopt));
  auto mixed = regs;
  mixed[4] = {0, 33}; // invertible source, but mixes origin and tile-local bits
  assert(!buildTileSelectionPlan({64, 256}, {64, 32}, mixed, lanes, warps, 0));
  auto duplicate = regs;
  duplicate.push_back({0, 0});
  assert(!buildTileSelectionPlan({64, 256}, {64, 32}, duplicate, lanes, warps, 0));
  std::cout << "PASS: " << checked
            << " coordinate checks; plain/swizzled stores and ring-slot guards; 7 fallback cases\n";
}
