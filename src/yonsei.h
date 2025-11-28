#include <ATen/Tensor.h>

#define HBM_PIM_SIMD_WIDTH 16
#define NUM_PIM_CHAN 64
#define NUM_PIM_RANK 1

namespace at {
namespace native {

Tensor yonsei(const Tensor &self, const Tensor &vec);
void read_tensor(const Tensor &self, const Tensor &vec, long int &m, long int &n, float *&data_m, float *&data_v);
void run_hbm_pim(long int m, long int n, float *&data_m, float *&data_v);

}
}
