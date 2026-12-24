#include <algorithm>
#include <cassert>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "add.hh"

namespace pimsim {

static size_t ceildiv(size_t a, size_t b) { return (a + b - 1) / b; }

static std::vector<unsigned> checkChannels(std::vector<unsigned> channels) {
  if (channels.empty())
    throw std::invalid_argument("Add: no channels given");
  if (std::set<unsigned>(channels.begin(), channels.end()).size() !=
      channels.size())
    throw std::invalid_argument("Add: duplicate channels");
  for (unsigned ch : channels) {
    if (ch >= Kernel::NumChannels)
      throw std::invalid_argument("Add: channel " + std::to_string(ch) +
                                  " is out of range [0, " +
                                  std::to_string(Kernel::NumChannels) + ")");
  }
  return channels;
}

static unsigned calcRowsPerOperand(size_t num_bursts, size_t num_channels) {
  size_t rows = ceildiv(num_bursts, num_channels * Add::BurstsPerTile *
                                        Add::TilesPerRow);
  if (rows * 3 > Add::RowEnd)
    throw std::invalid_argument(
        "Add: the operands need " + std::to_string(rows * 3) +
        " rows per bank, but only " + std::to_string(Add::RowEnd) +
        " are available; use more channels");
  return rows;
}

Add::Add(std::vector<unsigned> channels_, size_t size_)
    : channels(checkChannels(std::move(channels_))), size(size_),
      num_bursts(ceildiv(size, ElementsPerBurst)),
      rows_per_operand(calcRowsPerOperand(num_bursts, channels.size())) {}

unsigned Add::calcTiles(unsigned ch_i) const {
  size_t bursts = num_bursts / channels.size() +
                  (ch_i < num_bursts % channels.size() ? 1 : 0);
  return ceildiv(bursts, BurstsPerTile);
}

uint64_t Add::burstAddr(Operand operand, size_t burst) const {
  unsigned ch = channels[burst % channels.size()];
  size_t rest = burst / channels.size();
  unsigned bank = rest % Kernel::NumBanks;
  rest /= Kernel::NumBanks;
  return Kernel::genAddr(ch, bank,
                         operand * rows_per_operand + rest / Kernel::NumCols,
                         rest % Kernel::NumCols);
}

std::vector<DRAMSim::BurstType>
Add::convertInput(const std::vector<float> &input) const {
  assert(input.size() == size);

  // the tail of the last burst stays zero
  std::vector<DRAMSim::BurstType> input_bst(num_bursts);
  for (size_t i = 0; i < size; i++) {
    input_bst[i / ElementsPerBurst].fp16Data_[i % ElementsPerBurst] =
        convertF2H(input[i]);
  }

  return input_bst;
}

std::vector<float>
Add::convertOutput(const std::vector<DRAMSim::BurstType> &output_bst) const {
  assert(output_bst.size() == num_bursts);

  std::vector<float> output(size);
  for (size_t i = 0; i < size; i++) {
    output[i] = convertH2F(
        output_bst[i / ElementsPerBurst].fp16Data_[i % ElementsPerBurst]);
  }

  return output;
}

void Add::copyInput(DRAMSim::MultiChannelMemorySystem &mem, Operand operand,
                    const std::vector<DRAMSim::BurstType> &input_bst) const {
  assert(operand != Output);
  assert(input_bst.size() == num_bursts);

  for (size_t i = 0; i < num_bursts; i++) {
    mem.addTransaction(true, burstAddr(operand, i),
                       const_cast<DRAMSim::BurstType *>(&input_bst[i]));
  }

  for (unsigned ch : channels) {
    mem.addBarrier(ch);
  }
}

void Add::runPIM(DRAMSim::MultiChannelMemorySystem &mem, Kernel &kernel) const {
  using DRAMSim::PIMCmdType;
  using DRAMSim::PIMOpdType;

  static DRAMSim::BurstType bst_null;

  struct ChannelContext {
    unsigned ch;
    unsigned tiles;
  };

  std::vector<ChannelContext> ctxs;
  unsigned max_tiles = 0;
  for (unsigned ch_i = 0; ch_i < channels.size(); ch_i++) {
    unsigned tiles = calcTiles(ch_i);
    if (tiles == 0)
      continue;
    ctxs.push_back({channels[ch_i], tiles});
    max_tiles = std::max(max_tiles, tiles);
  }

  for (auto &ctx : ctxs) {
    kernel.parkIn(ctx.ch);
    kernel.enterHAB(ctx.ch);

    // Each command repeats over the 8 GRF entries, picked by the column address.
    // A write under NOP stores GRF_A to the even banks and GRF_B to the odd banks.
    std::vector<DRAMSim::PIMCmd> binary = {
        {PIMCmdType::FILL, PIMOpdType::GRF_A, PIMOpdType::EVEN_BANK},
        {PIMCmdType::ADD, PIMOpdType::GRF_A, PIMOpdType::GRF_A,
         PIMOpdType::EVEN_BANK, 1},
        {PIMCmdType::NOP, 7},
        {PIMCmdType::FILL, PIMOpdType::GRF_B, PIMOpdType::ODD_BANK},
        {PIMCmdType::ADD, PIMOpdType::GRF_B, PIMOpdType::GRF_B,
         PIMOpdType::ODD_BANK, 1},
        {PIMCmdType::NOP, 7},
    };
    if (ctx.tiles > 1)
      binary.emplace_back(PIMCmdType::JUMP, ctx.tiles - 1, binary.size() + 1);
    binary.emplace_back(PIMCmdType::EXIT, 0);

    kernel.program(ctx.ch, binary);
    kernel.enterPIM(ctx.ch);
  }

  for (unsigned tile = 0; tile < max_tiles; tile++) {
    for (auto &ctx : ctxs) {
      if (tile >= ctx.tiles)
        continue;

      unsigned row = tile / TilesPerRow;
      unsigned col = tile % TilesPerRow * Kernel::NumGRFA;

      for (unsigned b = 0; b < 2; b++) { // even, then odd banks
        for (Operand operand : {Input0, Input1, Output}) {
          for (unsigned grf = 0; grf < Kernel::NumGRFA; grf++) {
            uint64_t addr = Kernel::genAddr(
                ctx.ch, b, operand * rows_per_operand + row, col + grf);
            mem.addTransaction(operand == Output, addr, &bst_null);
          }
          mem.addBarrier(ctx.ch);
        }
      }
    }
  }

  for (auto &ctx : ctxs) {
    kernel.exitPIM(ctx.ch);
    kernel.exitHAB(ctx.ch);
    kernel.parkOut(ctx.ch);
  }
}

std::vector<DRAMSim::BurstType>
Add::getOutput(DRAMSim::MultiChannelMemorySystem &mem) const {
  std::vector<DRAMSim::BurstType> output_bst(num_bursts);
  for (size_t i = 0; i < num_bursts; i++) {
    mem.addTransaction(false, burstAddr(Output, i), &output_bst[i]);
  }
  return output_bst;
}

} // namespace pimsim
