#ifndef YONSEI_GEMV_HH
#define YONSEI_GEMV_HH

#include <utility>
#include <vector>

#include "Burst.h"
#include "FP16.h"
#include "MultiChannelMemorySystem.h"
#include "kernel.hh"

namespace pimsim {

class GeMV {
  std::vector<unsigned> calc_tot_tiles_by_channel() const;

public:
  GeMV(std::vector<unsigned> channels_, unsigned weight_height_,
       unsigned weight_width_);

  using T = fp16;

  static constexpr unsigned ElementsPerBurst =
      sizeof(DRAMSim::BurstType) / sizeof(T);
  static constexpr unsigned TileWidth = Kernel::NumGRFA * ElementsPerBurst;
  static constexpr unsigned TileHeight = Kernel::NumGRFB * Kernel::NumBanks;

  constexpr std::pair<unsigned, unsigned> addrToWeightIdx(unsigned ch_i,
                                                          unsigned bank,
                                                          unsigned row,
                                                          unsigned col) const {
    unsigned lj = col % Kernel::NumGRFA * ElementsPerBurst;
    unsigned row_col = row * Kernel::NumCols + col;
    unsigned li =
        row_col / Kernel::NumGRFA % Kernel::NumGRFB + bank * Kernel::NumGRFB;
    unsigned row_rest = row_col / (Kernel::NumGRFA * Kernel::NumGRFB);
    unsigned gidx = ch_i + (row_rest << channels_shift);
    unsigned tile_j = gidx % grid_width;
    unsigned tile_i = gidx / grid_width;
    return {tile_i * TileHeight + li, tile_j * TileWidth + lj};
  }

  constexpr std::tuple<unsigned, unsigned, unsigned, unsigned>
  weightIdxToAddr(unsigned i, unsigned j) const {
    unsigned li = i % TileHeight;
    unsigned lj = j % TileWidth;
    unsigned bank = li / Kernel::NumGRFA;
    unsigned tile_i = i / TileHeight;
    unsigned tile_j = j / TileWidth;
    unsigned gidx = tile_i * grid_width + tile_j;
    unsigned ch_i = gidx & ((1 << channels_shift) - 1);
    unsigned row_rest = gidx >> channels_shift;
    unsigned row_col = row_rest * (Kernel::NumGRFA * Kernel::NumGRFB) +
                       li % Kernel::NumGRFB * Kernel::NumGRFA +
                       lj / ElementsPerBurst;
    return {ch_i, bank, row_col / Kernel::NumCols, row_col % Kernel::NumCols};
  }

  std::vector<DRAMSim::BurstType>
  convertWeight(const std::vector<float> &weight) const;

  std::vector<DRAMSim::BurstType>
  convertInput(const std::vector<float> &input) const;

  void copyWeight(DRAMSim::MultiChannelMemorySystem &mem, uint64_t dst,
                  const std::vector<DRAMSim::BurstType> &weight_bst) const;

  void runPIM(DRAMSim::MultiChannelMemorySystem &mem, Kernel &kernel,
              uint64_t pim_partial_sum_base, uint64_t pim_weight_base,
              const std::vector<DRAMSim::BurstType> &input_bst) const;

  std::vector<DRAMSim::BurstType>
  getPartialSum(DRAMSim::MultiChannelMemorySystem &mem,
                uint64_t pim_partial_sum_base) const;

  std::vector<float> reducePartialSum(
      const std::vector<DRAMSim::BurstType> &partial_sum_bst) const;

  const std::vector<unsigned> channels;
  const unsigned channels_shift;
  const unsigned weight_height, weight_width;
  const unsigned grid_height, grid_width;
  const unsigned weight_bst_height, weight_bst_width;
  const std::vector<unsigned> tot_tiles_by_channel;
};

} // namespace pimsim

#endif
