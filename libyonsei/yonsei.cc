#include <cassert>
#include <cstdlib>
#include <memory>
#include <unordered_set>
#include <vector>

#include "MultiChannelMemorySystem.h"
#include "gemv.hh"
#include "kernel.hh"

std::vector<float> mv_yonsei(const std::vector<float> &weight,
                             const std::vector<float> &input,
                             const std::vector<unsigned> &channels) {
  unsigned weight_width = input.size();
  unsigned weight_height = weight.size() / weight_width;

  assert(weight.size() == weight_height * weight_width);

  // PIM_SYSTEM_INI overrides the system ini (as in pim-sim's PIMXferFixture)
  const char *system_ini = std::getenv("PIM_SYSTEM_INI");
  if (!system_ini)
#if 0
    system_ini = "system_hbm_64ch.ini";
#else
    system_ini = "third_party/pim-sim/system_hbm_64ch.ini";
#endif

  std::shared_ptr<DRAMSim::MultiChannelMemorySystem> mem =
      make_shared<DRAMSim::MultiChannelMemorySystem>(
          "third_party/pim-sim/ini/HBM2_samsung_2M_16B_x64.ini", system_ini,
          ".", "gemv", 256 * 64);

  pimsim::Kernel kernel(mem);

  std::unordered_set<unsigned> channels_set = {channels.begin(),
                                               channels.end()};
  assert(channels_set.size() == channels.size());
  for (auto ch : channels) {
    assert(ch < pimsim::Kernel::NumChannels);
  }

  pimsim::GeMV gemv(std::move(channels), weight_height, weight_width);

  auto weight_bst = gemv.convertWeight(weight);
  auto input_bst = gemv.convertInput(input);

  uint64_t pim_weight_base = pimsim::Kernel::genAddr(0, 0, 1000, 0);
  uint64_t pim_partial_sum_base = pimsim::Kernel::genAddr(0, 0, 1, 0);

  uint64_t c0 = mem->currentClockCycle;

  gemv.copyWeight(*mem, pim_weight_base, weight_bst);

  kernel.run();
  uint64_t c1 = mem->currentClockCycle;
  printf("copy_weight: %lu\n", (unsigned long)(c1 - c0));

  gemv.runPIM(*mem, kernel, pim_partial_sum_base, pim_weight_base, input_bst);

  kernel.run();
  uint64_t c2 = mem->currentClockCycle;
  printf("run_PIM: %lu\n", (unsigned long)(c2 - c1));

  auto partial_sum_bst = gemv.getPartialSum(*mem, pim_partial_sum_base);

  kernel.run();

  kernel.run();
  uint64_t c3 = mem->currentClockCycle;
  printf("copy_result: %lu\n", (unsigned long)(c3 - c2));

  printf("total: %lu\n", (unsigned long)(c3 - c0));

#if 0
  for (unsigned i = 0; i < partial_sum_bst.size(); i++) {
    printf("[%u] %s\n", i, partial_sum_bst[i].fp16ToStr().c_str());
  }
#endif

  return gemv.reducePartialSum(partial_sum_bst);
}
