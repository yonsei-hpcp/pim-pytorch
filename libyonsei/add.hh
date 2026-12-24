#ifndef YONSEI_ADD_HH
#define YONSEI_ADD_HH

#include <cstddef>
#include <cstdint>
#include <vector>

#include "Burst.h"
#include "FP16.h"
#include "MultiChannelMemorySystem.h"
#include "kernel.hh"

namespace pimsim {

// Element-wise addition of two vectors. Both operands and the result share one
// layout, `rows_per_operand` rows apart, so burst i of each sits in the same bank
// and column: burst -> channel -> bank -> column -> row, fastest first.
class Add {
public:
  using T = fp16;

  static constexpr unsigned ElementsPerBurst =
      sizeof(DRAMSim::BurstType) / sizeof(T);
  // Bursts a channel adds per iteration of the PIM program: a GRF file per bank
  static constexpr unsigned BurstsPerTile = Kernel::NumGRFA * Kernel::NumBanks;
  static constexpr unsigned TilesPerRow = Kernel::NumCols / Kernel::NumGRFA;
  // Rows from here on are reserved by the PIM die (mode registers, CRF/GRF/SRF)
  static constexpr unsigned RowEnd = 1 << 13;

  enum Operand : unsigned { Input0 = 0, Input1 = 1, Output = 2 };

  // Throws std::invalid_argument on a bad channel list, or if the operands do not
  // fit in the rows of the given channels.
  Add(std::vector<unsigned> channels_, size_t size_);

  std::vector<DRAMSim::BurstType>
  convertInput(const std::vector<float> &input) const;

  std::vector<float>
  convertOutput(const std::vector<DRAMSim::BurstType> &output_bst) const;

  // The bursts must outlive the next Kernel::run().
  void copyInput(DRAMSim::MultiChannelMemorySystem &mem, Operand operand,
                 const std::vector<DRAMSim::BurstType> &input_bst) const;

  void runPIM(DRAMSim::MultiChannelMemorySystem &mem, Kernel &kernel) const;

  // The data is valid once the memory system has drained.
  std::vector<DRAMSim::BurstType>
  getOutput(DRAMSim::MultiChannelMemorySystem &mem) const;

  const std::vector<unsigned> channels;
  const size_t size;
  const size_t num_bursts;
  const unsigned rows_per_operand;

private:
  unsigned calcTiles(unsigned ch_i) const;

  uint64_t burstAddr(Operand operand, size_t burst) const;
};

} // namespace pimsim

#endif
