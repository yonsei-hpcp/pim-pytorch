#ifndef YONSEI_DRAM_BUF_HH
#define YONSEI_DRAM_BUF_HH

#include <cstddef>
#include <cstdint>
#include <vector>

#include "Burst.h"
#include "MultiChannelMemorySystem.h"
#include "kernel.hh"

namespace pimsim {

// A plain DRAM buffer: bursts at consecutive physical addresses from `base`, so where
// the data lands (channels, banks, rows) is decided by the address mapping scheme
// alone, as for a buffer the host allocates in ordinary memory.
struct DRAMBuffer {
  // Rows the buffers may use: above the rows of the PIM layout, below the rows the
  // PIM die reserves (bit 13: mode registers, CRF/GRF/SRF).
  static constexpr unsigned RowBegin = 4096, RowEnd = 1 << 13;

  uint64_t base;
  size_t num_bursts;

  uint64_t addr(size_t i) const { return base + i * Kernel::BurstSize; }
  uint64_t end() const { return addr(num_bursts); }

  // Prints how the buffer spreads over channels and banks; throws std::runtime_error
  // if any burst falls outside rows [RowBegin, RowEnd) under the current scheme.
  void check(const char *name) const;

  void write(DRAMSim::MultiChannelMemorySystem &mem,
             const std::vector<DRAMSim::BurstType> &bst) const;

  // Sizes bst; the data is valid once the memory system has drained.
  void read(DRAMSim::MultiChannelMemorySystem &mem,
            std::vector<DRAMSim::BurstType> &bst) const;
};

} // namespace pimsim

#endif
