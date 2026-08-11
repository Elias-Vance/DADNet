import torch
from thop import profile
from Model.DADNet import HPCNet as net

device = "cuda"
model1 = net()
model=model1.to(device).eval()
dummy_input = torch.randn(1, 3, 512, 512).to(device)

# 统计params、FLOPs
flops, params = profile(model, inputs=(dummy_input,), verbose=False)
params_M = params / 1e6       # 百万M
gflops = flops / 1e9          # 十亿G

print(f"Params: {params_M:.2f} M")
print(f"GFLOPs: {gflops:.2f} G")