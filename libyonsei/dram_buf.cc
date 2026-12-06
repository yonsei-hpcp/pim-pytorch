#include <cassert>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "AddressMapping.h"
#include "dram_buf.hh"

namespace pimsim {

void DRAMBuffer::check(const char *name) const {
  DRAMSim::AddrMapping am; // decodes with the loaded configuration

  std::set<unsigned> chans;
  std::set<std::pair<unsigned, unsigned>> banks;
  unsigned row_lo = ~0u, row_hi = 0;
  size_t outside = 0;
  for (size_t i = 0; i < num_bursts; i++) {
    unsigned ch, ra, ba, ro, co;
    am.addressMapping(addr(i), ch, ra, ba, ro, co);
    chans.insert(ch);
    banks.insert({ch, ba});
    row_lo = std::min(row_lo, ro);
    row_hi = std::max(row_hi, ro);
    outside += ro < RowBegin || ro >= RowEnd;
  }

  printf("%s: %zu B over %zu channels, %zu banks, rows [%u, %u]\n", name,
         num_bursts * Kernel::BurstSize, chans.size(), banks.size(), row_lo,
         row_hi);

  if (outside)
    throw std::runtime_error(
        std::string(name) + ": " + std::to_string(outside) + " of " +
        std::to_string(num_bursts) + " bursts fall outside rows [" +
        std::to_string(RowBegin) + ", " + std::to_string(RowEnd) +
        ") under this address mapping scheme, over the PIM layout or the "
        "PIM-reserved rows");
}

void DRAMBuffer::write(DRAMSim::MultiChannelMemorySystem &mem,
                       const std::vector<DRAMSim::BurstType> &bst) const {
  assert(bst.size() == num_bursts);
  for (size_t i = 0; i < num_bursts; i++)
    mem.addTransaction(true, addr(i), const_cast<DRAMSim::BurstType *>(&bst[i]));
}

void DRAMBuffer::read(DRAMSim::MultiChannelMemorySystem &mem,
                      std::vector<DRAMSim::BurstType> &bst) const {
  bst.assign(num_bursts, DRAMSim::BurstType());
  for (size_t i = 0; i < num_bursts; i++)
    mem.addTransaction(false, addr(i), &bst[i]);
}

} // namespace pimsim
