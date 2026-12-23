import os
import torch

m, n = map(int, os.getenv("GEMV_SIZE", "1024x1024").split("x"))

thr = 0.02

mat = torch.randn(m, n)
# print("matrix size:", mat.size())
# print("matrix data:", mat)
# print()

vec = torch.randn(n)
# print("vector size:", vec.size())
# print("vector data:", vec)
# print()

mv_cpu = torch.mv(mat, vec)

# # print("cpu gemv size:", mv_cpu.size())
# print("cpu gemv rst:", mv_cpu)
# print()

num_channels = int(os.getenv("GEMV_NUM_CHANNELS", "32"))
mv_pim = torch.mv_yonsei(mat, vec, channels=torch.tensor(range(num_channels), dtype=torch.uint32))

# # print("pim gemv size:", mv_pim.size())
# print("pim gemv rst:", mv_pim)
# print()


err_sum = 0.0
for i in range(m):
    true_val = mv_cpu[i]
    pred_val = mv_pim[i]
    err = (true_val - pred_val).item()
    err = abs(err)
    err_sum += err

mae = err_sum / m

# print("mae [%]:", mae * 100)
# print()
# 
# if mae < thr:
#     print("==========")
#     print("  PASSED  ")
#     print("==========")
# else:
#     print("==========")
#     print("  FAILED  ")
#     print("==========")
