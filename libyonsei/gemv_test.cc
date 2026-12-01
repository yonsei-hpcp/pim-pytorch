#include <memory>

#include "MultiChannelMemorySystem.h"
#include "gemv.hh"
#include "kernel.hh"

int main() {
  const unsigned weight_width = 1024;
  const unsigned weight_height = 1024;

  std::vector<float> weight(weight_width * weight_height);
  for (unsigned i = 0; i < weight_height; i++) {
    for (unsigned j = 0; j < weight_height; j++) {
      weight[i * weight_width + j] =
          (float)(weight_height + i) / (weight_width + j);
    }
  }

  std::vector<float> input(weight_width);
  for (unsigned i = 0; i < weight_width; i++) {
    input[i] = i;
  }

  std::vector<float> answer(weight_height);
  for (unsigned i = 0; i < weight_height; i++) {
    for (unsigned j = 0; j < weight_width; j++) {
      answer[i] += weight[i * weight_width + j] * input[j];
    }
  }

  std::shared_ptr<DRAMSim::MultiChannelMemorySystem> mem =
      make_shared<DRAMSim::MultiChannelMemorySystem>(
          "third_party/pim-sim/ini/HBM2_samsung_2M_16B_x64.ini",
          "third_party/pim-sim/system_hbm_64ch.ini", ".", "gemv", 256 * 64);

  pimsim::Kernel kernel(mem);

  std::vector<unsigned> channels;
  for (unsigned i = 0; i < 32; i++) {
    channels.push_back(i);
  }
  pimsim::GeMV gemv(std::move(channels), weight_height, weight_width);

  auto weight_bst = gemv.convertWeight(weight);
  auto input_bst = gemv.convertInput(input);

#if 0
  printf("%s\n", input_bst.back().fp16ToStr().c_str());
#endif

  uint64_t pim_weight_base = pimsim::Kernel::genAddr(0, 0, 1000, 0);
  uint64_t pim_partial_sum_base = pimsim::Kernel::genAddr(0, 0, 1, 0);

  gemv.copyWeight(*mem, pim_weight_base, weight_bst);

  gemv.runPIM(*mem, kernel, pim_partial_sum_base, pim_weight_base, input_bst);

  auto partial_sum_bst = gemv.getPartialSum(*mem, pim_partial_sum_base);

  kernel.run();

#if 0
  for (unsigned i = 0; i < partial_sum_bst.size(); i++) {
    printf("partial_sums[%u] = %s\n", i,
           partial_sum_bst[i].fp16ToStr().c_str());
  }
#endif

  auto output = gemv.reducePartialSum(partial_sum_bst);

  float max_epsilon = 0;
  for (unsigned i = 0; i < weight_height; i++) {
    float a = answer[i];
    float x = output[i];
    float epsilon = std::abs(x - a) / a;
    max_epsilon = std::max(max_epsilon, epsilon);

#if 0
    printf("[%u] %f %f\n", i, a, x);
#endif
  }

  printf("Max epsilon: %f\n", max_epsilon);

#if 0
  {
    BurstType bst;
    mem->addTransaction(
        false, pim_weight_base + pimsim::Kernel::genAddr(0, 0, 2, 0), &bst);
    kernel.run();

    printf("%s\n", bst.fp16ToStr().c_str());
  }
#endif

  return 0;
}
