"""
Ablation: w/o DCRB
去掉 DCRB 跨分支交换, B/R 两分支在 DCRM 内完全独立, 其余结构与完整 DADNet 一致.
用法: 在 train.py 中将模型 import 改为
    from Model.ablations.DADNet_woDCRB import HPCNet as mfdnet
并修改 session 名称, 避免覆盖完整模型的 checkpoint.
"""
import torch.nn as nn
from Model import DADNet as base


class IdentityExchange(nn.Module):
    """替代 DCRB: 不做任何跨分支交换, 直接透传两分支特征."""
    def forward(self, xB_res, xR_res):
        return [xB_res, xR_res]


class HPCNet(base.HPCNet):
    def __init__(self, in_c=3, out_c=3, n_feat=48, kernel_size=3, reduction=4, num_tb=4, bias=False):
        super(HPCNet, self).__init__(in_c, out_c, n_feat, kernel_size, reduction, num_tb, bias)
        # 将所有 DCRM (crb_0/1/2 及深层精炼 crb_3) 中的 DCRB 替换为恒等交换
        for m in self.modules():
            if isinstance(m, base.DCRM):
                m.DCRB = IdentityExchange()


if __name__ == '__main__':
    import torch
    model = HPCNet()
    x = torch.randn(1, 3, 64, 64)
    imitation, streak, rain_out = model(x)
    print('img_B:', imitation.shape, 'streak:', streak.shape, 'rain_out:', rain_out.shape)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Params: {n_params / 1e6:.3f} M')
