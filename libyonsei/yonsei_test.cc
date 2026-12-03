#include <cstdio>
#include <vector>
#include <cmath>
#include <cstdlib>

std::vector<float> mv_yonsei(const std::vector<float> &weight,
                             const std::vector<float> &input,
                             const std::vector<unsigned> &channels);

int main() {
  // GEMV_SIZE=<height>x<width>, GEMV_NUM_CHANNELS=<n>, as in src/gemv.py
  unsigned weight_height = 1024, weight_width = 1024, num_channels = 32;
  if (const char *s = std::getenv("GEMV_SIZE"))
    std::sscanf(s, "%ux%u", &weight_height, &weight_width);
  if (const char *s = std::getenv("GEMV_NUM_CHANNELS"))
    num_channels = std::atoi(s);

  std::vector<float> weight(weight_width * weight_height);
  for (unsigned i = 0; i < weight_height; i++) {
    for (unsigned j = 0; j < weight_width; j++) {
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
  for (unsigned i = 0; i < num_channels; i++) {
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
