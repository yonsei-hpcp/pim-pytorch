#ifndef __YONSEI_H__
#define __YONSEI_H__

#include <ATen/Tensor.h>

#define HBM_PIM_SIMD_WIDTH 16
#define NUM_PIM_CHAN 1
#define NUM_PIM_RANK 1

namespace at {
namespace native {

class Yonsei {
public:
  Tensor yonsei(Tensor &result, const Tensor &self, const Tensor &vec);
  void run_hbm_pim(Tensor &result, const Tensor &self, const Tensor &vec);
};

}
}

#endif
