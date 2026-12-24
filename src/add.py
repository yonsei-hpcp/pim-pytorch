import os
import torch

size = tuple(map(int, os.getenv("ADD_SIZE", "1048576").split("x")))
num_channels = int(os.getenv("ADD_NUM_CHANNELS", "32"))

a = torch.randn(size)
b = torch.randn(size)

add_pim = torch.add_yonsei(a, b, channels=torch.arange(num_channels))

# PIM adds in fp16: round the operands first, then the sum
add_ref = (a.half() + b.half()).float()

max_err = (add_pim - add_ref).abs().max().item()
# print("max error vs fp16 add:", max_err)
# print("max error vs fp32 add:", (add_pim - (a + b)).abs().max().item())
# print("PASSED" if max_err == 0 else "FAILED")
