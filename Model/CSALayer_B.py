import torch.nn as nn
import torch
# 背景分支专用
class DynamicCSALayer_B(nn.Module):
    def __init__(self, channels, reduction=16, bias=False):
        super().__init__()
        # 通道注意力分支
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=bias),
            nn.Sigmoid()
        )

        # 轻量级空间注意力分支
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=5, padding=2, bias=False),
            nn.Sigmoid()
        )

        # 动态融合权重（可学习）,初始设为0.7
        self.alpha = nn.Parameter(torch.tensor(0.847), requires_grad=True)

    def forward(self, x):
        # 通道注意力
        ca = self.channel_fc(self.avg_pool(x))

        # 空间注意力
        sa = self.spatial_conv(x)

        #强制把alpha限制在0-1之间
        alpha = torch.sigmoid(self.alpha)

        # 动态融合：alpha控制通道/空间权重
        att = alpha * ca + (1 - alpha) * sa
        return x * att