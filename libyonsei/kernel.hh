#ifndef YONSEI_KERNEL_HH
#define YONSEI_KERNEL_HH

#include <memory>
#include <vector>

#include "Burst.h"
#include "MultiChannelMemorySystem.h"

namespace pimsim {

class Kernel {
public:
  Kernel(std::shared_ptr<DRAMSim::MultiChannelMemorySystem> mem_);

  void parkIn(unsigned ch);

  void parkOut(unsigned ch);

  void enterHAB(unsigned ch);
  void exitHAB(unsigned ch);
  void enterPIM(unsigned ch, bool zeroGRFA = false, bool zeroGRFB = false);
  void exitPIM(unsigned ch);

  void program(unsigned ch, const std::vector<DRAMSim::PIMCmd> &binary);

  void run();

  static constexpr unsigned OffsetBits = 5;
  static constexpr unsigned ChannelBits = 6;
  static constexpr unsigned BankBits = 4;
  static constexpr unsigned ColBits = 5;

  static constexpr unsigned BurstSize = 1 << OffsetBits;
  static constexpr unsigned NumChannels = 1 << ChannelBits;
  static constexpr unsigned NumBanks = 1 << BankBits;
  static constexpr unsigned NumCols = 1 << ColBits;

  static constexpr unsigned NumGRFA = 8, NumGRFB = 8;

  static constexpr uint64_t PIMRegs = 0x3fff;
  static constexpr uint64_t ABMR = 0x27ff;
  static constexpr uint64_t SBMR = 0x2fff;

  static inline constexpr uint64_t genAddr(unsigned ch, unsigned bank,
                                           unsigned row, unsigned col) {
    return (((((((uint64_t)row << ColBits) | (uint64_t)col) << BankBits) |
              (uint64_t)bank)
             << ChannelBits) |
            (uint64_t)ch)
           << OffsetBits;
  }

private:
  std::shared_ptr<DRAMSim::MultiChannelMemorySystem> mem;

  DRAMSim::BurstType bst_null;
  DRAMSim::BurstType bst_zero;

  std::deque<DRAMSim::BurstType> tmp_bst;
};

} // namespace pimsim

#endif
