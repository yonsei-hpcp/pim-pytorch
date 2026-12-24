#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

std::pair<std::vector<float>, std::vector<float>>
mv_add_yonsei(const std::vector<float> &weight, const std::vector<float> &input,
              const std::vector<float> &a, const std::vector<float> &b,
              const std::vector<unsigned> &mv_channels,
              const std::vector<unsigned> &add_channels);

static unsigned env(const char *name, unsigned value) {
  const char *s = std::getenv(name);
  return s ? std::strtoul(s, nullptr, 10) : value;
}

int main() {
  // The sizes and channel counts are set as in src/mv_add.py
  unsigned height = 1024, width = 1024;
  if (const char *s = std::getenv("GEMV_SIZE"))
    std::sscanf(s, "%ux%u", &height, &width);
  unsigned size = env("ADD_SIZE", 1024 * 1024);
  unsigned mv_num = env("GEMV_NUM_CHANNELS", 32);
  unsigned add_num = env("ADD_NUM_CHANNELS", 32);

  std::vector<float> weight((size_t)height * width), input(width);
  std::vector<float> answer(height);
  for (unsigned j = 0; j < width; j++)
    input[j] = j % 7;
  for (unsigned i = 0; i < height; i++) {
    for (unsigned j = 0; j < width; j++) {
      weight[(size_t)i * width + j] = (float)(height + i) / (width + j);
      answer[i] += weight[(size_t)i * width + j] * input[j];
    }
  }

  // small integers, so that fp16 holds every operand and sum exactly
  std::vector<float> a(size), b(size);
  for (unsigned i = 0; i < size; i++) {
    a[i] = i % 1021;
    b[i] = -(float)(i % 509) * 2;
  }

  std::vector<unsigned> mv_channels, add_channels;
  for (unsigned i = 0; i < mv_num; i++)
    mv_channels.push_back(i);
  for (unsigned i = 0; i < add_num; i++)
    add_channels.push_back(mv_num + i);

  auto [mv, sum] =
      mv_add_yonsei(weight, input, a, b, mv_channels, add_channels);

  float max_epsilon = 0;
  for (unsigned i = 0; i < height; i++)
    max_epsilon =
        std::max(max_epsilon, std::abs(mv[i] - answer[i]) / std::abs(answer[i]));

  size_t wrong = sum.size() != size;
  for (size_t i = 0; i < sum.size(); i++)
    wrong += sum[i] != a[i] + b[i];

  printf("mv max epsilon: %f\n", max_epsilon);
  printf("add wrong elements: %zu of %u\n", wrong, size);
  return wrong != 0 || !(max_epsilon < 0.02f);
}
