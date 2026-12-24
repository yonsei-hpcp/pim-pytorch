import os
import torch

m, n = map(int, os.getenv("GEMV_SIZE", "1024x1024").split("x"))
size = int(os.getenv("ADD_SIZE", "1048576"))
mv_num_channels = int(os.getenv("GEMV_NUM_CHANNELS", "32"))
add_num_channels = int(os.getenv("ADD_NUM_CHANNELS", "32"))

mat = torch.randn(m, n)
vec = torch.randn(n)
a = torch.randn(size)
b = torch.randn(size)

# GEMV on the first channels, ADD on the ones right after them
channels = torch.arange(mv_num_channels + add_num_channels)

mv_pim, add_pim = torch.mv_add_yonsei(
    mat, vec, a, b,
    mv_channels=channels[:mv_num_channels],
    add_channels=channels[mv_num_channels:],
)
