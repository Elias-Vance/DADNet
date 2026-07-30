import torch
import torch.nn as nn
import torch.nn.functional as F

# 雨分支专用：通道 + 四方向条带空间注意力
class StripConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, direction, kernel_size=7, bias=False):
        super().__init__()
        self.kernel_size = kernel_size
        kernel = torch.zeros((out_channels, in_channels, kernel_size, kernel_size))

        base_val = 1.0 / kernel_size
        noise_scale = 0.01

        if direction == 0:
            noise = torch.randn(out_channels, in_channels, 1) * noise_scale
            kernel[:, :, kernel_size // 2, :] = base_val + noise  # 统一shape
        elif direction == 90:
            noise = torch.randn(out_channels, in_channels, 1) * noise_scale
            kernel[:, :, :, kernel_size // 2] = base_val + noise
        elif direction == 45:
            noise = torch.randn(out_channels, in_channels, kernel_size) * noise_scale
            for i in range(kernel_size):
                kernel[:, :, i, i] = base_val + noise[:, :, i]
        elif direction == 135:
            noise = torch.randn(out_channels, in_channels, kernel_size) * noise_scale
            for i in range(kernel_size):
                kernel[:, :, i, kernel_size - 1 - i] = base_val + noise[:, :, i]

        self.weight = nn.Parameter(kernel)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        return F.conv2d(x, self.weight, bias=self.bias, padding=self.kernel_size // 2)

class CSALayer_R(nn.Module):
    def __init__(self, channels, reduction=16, bias=False):
        super().__init__()
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=bias),
            nn.Sigmoid()
        )
        # 四方向条带空间注意力（输入固定为2通道: mean+max）
        self.strip0 = StripConv2d(2, 1, 0, 7)
        self.strip90 = StripConv2d(2, 1, 90, 7)
        self.strip45 = StripConv2d(2, 1, 45, 7)
        self.strip135 = StripConv2d(2, 1, 135, 7)
        self.fusion = nn.Conv2d(4, 1, 1, bias=True)  # 确保有bias
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道注意力
        y_c = self.channel_fc(self.avg_pool(x))
        x_c = x * y_c

        # 空间注意力：对原始特征 x 提取，避免通道加权后的分布漂移
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_map = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]

        s0 = self.strip0(spatial_map)
        s90 = self.strip90(spatial_map)
        s45 = self.strip45(spatial_map)
        s135 = self.strip135(spatial_map)
        
        spatial_feat = torch.cat([s0, s90, s45, s135], dim=1)  # [B, 4, H, W]
        y_s = self.sigmoid(self.fusion(spatial_feat))
        
        return x_c * y_s