import os
import torch

size = map(int, os.getenv("ADD_SIZE", "1048576")
num_channels = int(os.getenv("ADD_NUM_CHANNELS", "32"))

a = torch.randn(size)
b = torch.randn(size)

add_pim = torch.add_yonsei(a, b, channels=torch.arange(num_channels))
