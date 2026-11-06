#include <cassert>

#include "Burst.h"
#include "gemv.hh"

namespace pimsim {

template <typename T> static constexpr T ceildiv(T a, T b) {
  return (a + b - 1) / b;
}
template <typename T> static constexpr T flog2(T a) {
  T y = 0;
  while (2 << y <= a)
    y++;
  return y;
}

std::vector<unsigned> GeMV::calc_tot_tiles_by_channel() const {
  std::vector<unsigned> res(channels.size());

  unsigned tot_tiles = grid_height * grid_width;
  unsigned tiles_low = tot_tiles / channels.size();
  unsigned remaining_tiles = tot_tiles - tiles_low * channels.size();
  for (unsigned i = 0; i < channels.size(); i++) {
    res[i] = tiles_low + (i < remaining_tiles ? 1 : 0);
  }

  return res;
}

GeMV::GeMV(std::vector<unsigned> channels_, unsigned weight_height_,
           unsigned weight_width_)
    : channels(std::move(channels_)), channels_shift(flog2(channels.size())),
      weight_height(weight_height_), weight_width(weight_width_),
      grid_height(ceildiv(weight_height, TileHeight)),
      grid_width(ceildiv(weight_width, TileWidth)),
      weight_bst_height(grid_height * TileHeight),
      weight_bst_width(grid_width * TileWidth / ElementsPerBurst),
      tot_tiles_by_channel(calc_tot_tiles_by_channel()) {
  assert(channels.size() == 1 << channels_shift);
}

std::vector<DRAMSim::BurstType>
GeMV ::convertWeight(const std::vector<float> &weight) const {
  assert(weight.size() == weight_height * weight_width);

  std::vector<BurstType> weight_bst(weight_bst_height * weight_bst_width);

  for (unsigned i = 0; i < weight_height; i++) {
    for (unsigned j = 0; j < weight_width; j++) {
      weight_bst[i * weight_bst_width + j / ElementsPerBurst]
          .fp16Data_[j % ElementsPerBurst] =
          convertF2H(weight[i * weight_width + j]);
    }
  }

  return weight_bst;
}

std::vector<DRAMSim::BurstType>
GeMV ::convertInput(const std::vector<float> &input) const {
  assert(input.size() == weight_width);

  std::vector<BurstType> input_bst(weight_bst_width);

  for (unsigned i = 0; i < weight_width; i++) {
    input_bst[i / ElementsPerBurst].fp16Data_[i % ElementsPerBurst] =
        convertF2H(input[i]);
  }

  return input_bst;
}

void GeMV::copyWeight(DRAMSim::MultiChannelMemorySystem &mem, uint64_t dst,
                      const std::vector<DRAMSim::BurstType> &weight_bst) const {
  assert(weight_bst.size() == weight_bst_height * weight_bst_width);

  for (unsigned gi = 0; gi < grid_height; gi++) {
    for (unsigned gj = 0; gj < grid_width; gj++) {
      for (unsigned li = 0; li < TileHeight; li++) {
        for (unsigned lj = 0; lj < TileWidth; lj += ElementsPerBurst) {
          unsigned i = gi * TileHeight + li;
          unsigned j = gj * TileWidth + lj;
          auto [ch_i, bank, row, col] = weightIdxToAddr(i, j);

          assert(addrToWeightIdx(ch_i, bank, row, col) == std::make_pair(i, j));

          uint64_t addr = dst + Kernel::genAddr(channels[ch_i], bank, row, col);
          const BurstType &bst =
              weight_bst[i * weight_bst_width + j / ElementsPerBurst];

          mem.addTransaction(true, addr, const_cast<BurstType *>(&bst));

#if 0
      printf("[%u][%u] %s\n", i, j, bst.fp16ToStr().c_str());
#endif
        }
      }
    }
  }

  for (unsigned ch : channels) {
    mem.addBarrier(ch);
  }
}

void GeMV::runPIM(DRAMSim::MultiChannelMemorySystem &mem, Kernel &kernel,
                  uint64_t pim_partial_sum_base, uint64_t pim_weight_base,
                  const std::vector<DRAMSim::BurstType> &input_bst) const {
  assert(input_bst.size() == weight_bst_width);

  static DRAMSim::BurstType bst_null;
  static const DRAMSim::BurstType bst_zero;

  for (unsigned ch : channels) {
    kernel.parkIn(ch);

    kernel.enterHAB(ch);
  }

  for (unsigned ch_i = 0; ch_i < channels.size(); ch_i++) {
    std::vector<DRAMSim::PIMCmd> binary = {
        {DRAMSim::PIMCmdType::MAC, DRAMSim::PIMOpdType::GRF_B,
         DRAMSim::PIMOpdType::GRF_A, DRAMSim::PIMOpdType::EVEN_BANK, 1},
        {DRAMSim::PIMCmdType::JUMP, 7, 2},
        {DRAMSim::PIMCmdType::NOP, 7},
        {DRAMSim::PIMCmdType::MAC, DRAMSim::PIMOpdType::GRF_B,
         DRAMSim::PIMOpdType::GRF_A, DRAMSim::PIMOpdType::ODD_BANK, 1},
        {DRAMSim::PIMCmdType::JUMP, 7, 2},
        {DRAMSim::PIMCmdType::NOP, 7},
    };
    unsigned n = tot_tiles_by_channel[ch_i];
    if (n == 0)
      binary.clear();
    else if (n != 1)
      binary.emplace_back(DRAMSim::PIMCmdType::JUMP, n, binary.size() + 1);
    binary.emplace_back(DRAMSim::PIMCmdType::EXIT, 0);

    kernel.program(channels[ch_i], binary);
  }

  struct ThreadGroupContext {
    unsigned ch_i, ch;
    unsigned gi, gj;
    bool finish;
  };

  unsigned dgi = channels.size() / grid_width;
  unsigned dgj = channels.size() % grid_width;

  std::vector<ThreadGroupContext> tgs(channels.size());
  unsigned unfinished_tgs = tgs.size();
  for (unsigned i = 0; i < tgs.size(); i++) {
    auto &tg = tgs[i];
    tg.ch_i = i;
    tg.ch = channels[i];
    tg.gi = i / grid_width;
    tg.gj = i % grid_width;
    tg.finish = false;
  }

  while (unfinished_tgs != 0) {
    for (auto &tg : tgs) {
      if (tg.finish)
        continue;

      if (tg.gi >= grid_height) {
        tg.finish = true;
        --unfinished_tgs;
        continue;
      }

      kernel.enterPIM(tg.ch, false, true);

      assert(Kernel::NumGRFA * ElementsPerBurst == TileWidth);
      for (unsigned grfa = 0; grfa < Kernel::NumGRFA; grfa++) {
        const BurstType &bst =
            input_bst[tg.gj * TileWidth / ElementsPerBurst + grfa];
        uint64_t addr = Kernel::genAddr(tg.ch, 0, Kernel::PIMRegs, 0x8 + grfa);
        mem.addTransaction(true, addr, const_cast<BurstType *>(&bst));
      }

      mem.addBarrier(tg.ch);

      auto [ch_i, bank, row, col] =
          weightIdxToAddr(tg.gi * TileHeight, tg.gj * TileWidth);
      assert(ch_i == tg.ch_i);
      assert(bank == 0);
      assert(col == 0);

      for (unsigned b = 0; b < 2; b++) {
        for (unsigned grfb = 0; grfb < Kernel::NumGRFB; grfb++) {
          for (unsigned grfa = 0; grfa < Kernel::NumGRFA; grfa++) {
            unsigned row_col = grfb * Kernel::NumGRFA + grfa;
            uint64_t addr =
                pim_weight_base +
                Kernel::genAddr(tg.ch, b, row + row_col / Kernel::NumCols,
                                row_col % Kernel::NumCols);
            mem.addTransaction(false, addr, &bst_null);
#if 0
            printf("%u %u %u %u\n", tg.ch, b, row + row_col / Kernel::NumCols,
                   row_col % Kernel::NumCols);
#endif
          }
          mem.addBarrier(tg.ch);
        }

        for (unsigned grfb = 0; grfb < Kernel::NumGRFB; grfb++) {
          unsigned row_col =
              (((tg.gi * grid_width + tg.gj) >> channels_shift) * 2 + b) *
                  Kernel::NumGRFB +
              grfb;
          uint64_t addr = pim_partial_sum_base +
                          Kernel::genAddr(tg.ch, 1, row_col / Kernel::NumCols,
                                          row_col % Kernel::NumCols);
          mem.addTransaction(true, addr, &bst_null);
        }

        if (b == 0) {
          for (unsigned grfb = 0; grfb < Kernel::NumGRFB; grfb++) {
            uint64_t addr =
                Kernel::genAddr(tg.ch, 0, Kernel::PIMRegs, 0x18 + grfb);
            mem.addTransaction(true, addr, const_cast<BurstType *>(&bst_zero));
          }
        } else
          mem.addBarrier(tg.ch);
      }

      kernel.exitPIM(tg.ch);

      tg.gi += dgi;
      tg.gj += dgj;
      if (tg.gj >= grid_width) {
        tg.gj -= grid_width;
        tg.gi++;
      }
    }
  }

  for (unsigned ch : channels) {
    kernel.exitHAB(ch);

    kernel.parkOut(ch);
  }
}

std::vector<DRAMSim::BurstType>
GeMV::getPartialSum(DRAMSim::MultiChannelMemorySystem &mem,
                    uint64_t pim_partial_sum_base) const {
  std::vector<BurstType> partial_sums(grid_height * grid_width *
                                      Kernel::NumBanks * Kernel::NumGRFB);
  struct ThreadGroupContext {
    unsigned ch_i, ch;
    unsigned gi, gj;
    bool finish;
  };

  unsigned dgi = channels.size() / grid_width;
  unsigned dgj = channels.size() % grid_width;

  std::vector<ThreadGroupContext> tgs(channels.size());
  unsigned unfinished_tgs = tgs.size();
  for (unsigned i = 0; i < tgs.size(); i++) {
    auto &tg = tgs[i];
    tg.ch_i = i;
    tg.ch = channels[i];
    tg.gi = i / grid_width;
    tg.gj = i % grid_width;
    tg.finish = false;
  }

  while (unfinished_tgs != 0) {
    for (auto &tg : tgs) {
      if (tg.finish)
        continue;

      if (tg.gi >= grid_height) {
        tg.finish = true;
        --unfinished_tgs;
        continue;
      }

      for (unsigned bi = 0; bi < Kernel::NumBanks; bi++) {
        for (unsigned grfb = 0; grfb < Kernel::NumGRFB; grfb++) {
          unsigned row_col =
              (((tg.gi * grid_width + tg.gj) >> channels_shift) * 2 +
               (bi % 2)) *
                  Kernel::NumGRFB +
              grfb;
          uint64_t addr =
              pim_partial_sum_base + Kernel::genAddr(tg.ch, bi / 2 * 2 + 1,
                                                     row_col / Kernel::NumCols,
                                                     row_col % Kernel::NumCols);
          const BurstType &bst =
              partial_sums[((tg.gi * grid_width + tg.gj) * Kernel::NumBanks +
                            bi) *
                               Kernel::NumGRFB +
                           grfb];

#if 0
          printf("[%u] <- (%u, %u, %u, %u)\n",
                 (unsigned)(&bst - partial_sums.data()), tg.ch, bi / 2 * 2 + 1,
                 row_col / Kernel::NumCols, row_col % Kernel::NumCols);
#endif

          mem.addTransaction(false, addr, const_cast<BurstType *>(&bst));
        }
      }

      tg.gi += dgi;
      tg.gj += dgj;
      if (tg.gj >= grid_width) {
        tg.gj -= grid_width;
        tg.gi++;
      }
    }
  }

  return partial_sums;
}

std::vector<float> GeMV::reducePartialSum(
    const std::vector<DRAMSim::BurstType> &partial_sum_bst) const {
  assert(partial_sum_bst.size() ==
         grid_height * grid_width * Kernel::NumBanks * Kernel::NumGRFB);
  std::vector<float> output(weight_height);

  for (unsigned gi = 0; gi < grid_height; gi++) {
    for (unsigned j = 0; j < grid_width; j++) {
      for (unsigned li = 0; li < Kernel::NumBanks * Kernel::NumGRFB; li++) {
        const BurstType &bst =
            partial_sum_bst[gi * (grid_width * Kernel::NumBanks *
                                  Kernel::NumGRFB) +
                            j * Kernel::NumBanks * Kernel::NumGRFB + li];
        unsigned i = gi * Kernel::NumBanks * Kernel::NumGRFB + li;
        if (i >= output.size())
          break;
        for (unsigned lj = 0; lj < ElementsPerBurst; lj++) {
          output[i] += convertH2F(bst.fp16Data_[lj]);
        }
      }
    }
  }

  return output;
}

} // namespace pimsim
