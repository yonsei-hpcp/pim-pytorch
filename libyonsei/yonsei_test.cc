#include <cstdio>
#include <vector>
#include <cstdlib>

std::vector<float> mv_yonsei(const std::vector<float> &weight,
                             const std::vector<float> &input,
                             const std::vector<unsigned> &channels);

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


  std::vector<unsigned> channels;
  for (unsigned i = 0; i < 32; i++) {
    channels.push_back(i);
  }

  auto output = mv_yonsei(weight, input, channels);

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
