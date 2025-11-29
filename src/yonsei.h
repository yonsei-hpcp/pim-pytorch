#ifndef __YONSEI_H__
#define __YONSEI_H__

#include <ATen/Tensor.h>

#define HBM_PIM_SIMD_WIDTH 16
#define NUM_PIM_CHAN 64
#define NUM_PIM_RANK 1

namespace at {
namespace native {

class Yonsei {
public:
  Tensor yonsei(const Tensor &self, const Tensor &vec);
  void run_hbm_pim(long int m, long int n, const Tensor &self, const Tensor &vec, Tensor &mv);
};

}
}

#endif
