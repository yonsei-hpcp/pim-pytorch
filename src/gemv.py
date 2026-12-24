import os
import torch

m, n = map(int, os.getenv("GEMV_SIZE", "1024x1024").split("x"))
num_channels = int(os.getenv("GEMV_NUM_CHANNELS", "32"))

mat = torch.randn(m, n)
vec = torch.randn(n)

mv_pim = torch.mv_yonsei(mat, vec, channels=torch.tensor(range(num_channels), dtype=torch.uint32))
