#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

std::vector<float> add_yonsei(const std::vector<float> &a,
                              const std::vector<float> &b,
                              const std::vector<unsigned> &channels);

int main() {
  // ADD_SIZE=<n>, ADD_NUM_CHANNELS=<n>, as in src/add.py
  size_t size = 1024 * 1024;
  unsigned num_channels = 32;
  if (const char *s = std::getenv("ADD_SIZE"))
    size = std::strtoull(s, nullptr, 10);
  if (const char *s = std::getenv("ADD_NUM_CHANNELS"))
    num_channels = std::atoi(s);

  // small integers, so that fp16 holds every operand and sum exactly
  std::vector<float> a(size), b(size);
  for (size_t i = 0; i < size; i++) {
    a[i] = i % 1021;
    b[i] = -(float)(i % 509) * 2;
  }

  std::vector<unsigned> channels;
  for (unsigned i = 0; i < num_channels; i++)
    channels.push_back(i);

  auto output = add_yonsei(a, b, channels);

  size_t wrong = output.size() != size;
  for (size_t i = 0; i < output.size(); i++)
    wrong += output[i] != a[i] + b[i];

  printf("Wrong elements: %zu of %zu\n", wrong, size);
  return wrong != 0;
}
