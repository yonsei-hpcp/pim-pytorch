#include "yonsei.h"
#include <cstdio>

namespace at {
namespace native {

Tensor yonsei(const Tensor &self, const Tensor &vec){
  auto m = self.size(0);
  auto n = self.size(1);

  float *data_m = new float[m * n];
  for (auto i = 0; i < m; ++i) {
    for (auto j = 0; j < n; ++j) {
      auto idx = i * n + j;
      data_m[idx] = *(self.const_data_ptr<float>() + idx);
    }
  }

  float *data_v = new float[n];
  for (auto j = 0; j < n; ++j) {
      data_v[j] = *(vec.const_data_ptr<float>() + j);
  }

  printf("yonsei m %ld\n", m);
  printf("yonsei n %ld\n", n);
  for (auto i = 0; i < m; ++i) {
    for (auto j = 0; j < n; ++j) {
      auto idx = i * n + j;
      printf("yonsei matrix (%d, %d) --> %lf\n", i, j, data_m[idx]);
    }
  }
  for (auto j = 0; j < n; ++j) {
    printf("yonsei vector %d --> %lf\n", j, data_v[j]);
  }

  delete[] data_m;
  delete[] data_v;
  return self;
}

}
}
