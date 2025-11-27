import torch

mat = torch.randn(2, 3)
print(mat)

vec = torch.randn(3)
print(vec)

mv = torch.mv(mat, vec)
print(mv)
