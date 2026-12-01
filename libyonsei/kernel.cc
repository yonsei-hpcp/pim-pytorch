#include <cassert>

#include "kernel.hh"

namespace pimsim {

Kernel::Kernel(std::shared_ptr<DRAMSim::MultiChannelMemorySystem> mem_)
    : mem(std::move(mem_)) {
  bst_zero.set((uint32_t)0);
}

void Kernel::parkIn(unsigned ch) {
  for (unsigned i = 0; i < NumBanks; i++) {
    mem->addTransaction(false, genAddr(ch, i, 1 << 13, 0), &bst_null);
  }
  mem->addBarrier(ch);
}

void Kernel::parkOut(unsigned ch) {
  for (unsigned i = 0; i < NumBanks; i++) {
    mem->addTransaction(false, genAddr(ch, i, 1 << 13, 0), &bst_null);
  }
  mem->addBarrier(ch);
}

void Kernel::enterHAB(unsigned ch) {
  mem->addTransaction(true, genAddr(ch, 0, ABMR, 0x1f), &bst_null);
  mem->addTransaction(true, genAddr(ch, 1, ABMR, 0x1f), &bst_null);
  mem->addTransaction(true, genAddr(ch, 8, ABMR, 0x1f), &bst_null);
  mem->addTransaction(true, genAddr(ch, 9, ABMR, 0x1f), &bst_null);
  mem->addBarrier(ch);
}
void Kernel::exitHAB(unsigned ch) {
  mem->addTransaction(true, genAddr(ch, 0, SBMR, 0), &bst_null);
  mem->addTransaction(true, genAddr(ch, 1, SBMR, 0), &bst_null);
  mem->addBarrier(ch);
}
void Kernel::enterPIM(unsigned ch, bool zeroGRFA, bool zeroGRFB) {
  tmp_bst.emplace_back();
  auto &bst = tmp_bst.back();
  bst.u8Data_[0] = 1;
  bst.u8Data_[20] = zeroGRFA ? 1 : 0;
  bst.u8Data_[21] = zeroGRFB ? 1 : 0;
  mem->addTransaction(true, genAddr(ch, 0, PIMRegs, 0), &bst);
  mem->addBarrier(ch);
}
void Kernel::exitPIM(unsigned ch) {
  mem->addTransaction(true, genAddr(ch, 0, PIMRegs, 0), &bst_zero);
  mem->addBarrier(ch);
}

void Kernel::program(unsigned ch, const std::vector<DRAMSim::PIMCmd> &binary) {
  assert(binary.size() <= 32);

  for (unsigned i = 0; i < 4; i++) {
    tmp_bst.emplace_back();
    auto &bst = tmp_bst.back();

    for (auto &x : bst.u32Data_) {
      x = DRAMSim::PIMCmd(DRAMSim::PIMCmdType::NOP, 0).toInt();
    }

    for (unsigned j = 0; j < 8; j++) {
      if (i * 8 + j >= binary.size())
        break;
      bst.u32Data_[j] = binary[i * 8 + j].toInt();
    }

    mem->addTransaction(true, genAddr(ch, 0, PIMRegs, 0x4 + i), &bst);
  }

  mem->addBarrier(ch);
}

void Kernel::run() {
  while (mem->hasPendingTransactions()) {
    mem->update();
  }

  tmp_bst.clear();
}

} // namespace pimsim
