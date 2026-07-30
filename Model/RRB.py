import torch
import torch.nn as nn
# --- Resolution Reconstruction Block ---
class RRB(nn.Module):
    def __init__(self, n_feat, kernel_size, act, bias, in_channels=3):
        super(RRB, self).__init__()

        # 1. 浅层特征提取器 (用于从原始输入提取高频细节)
        self.shallow_extract_b = nn.Sequential(
            nn.Conv2d(in_channels, n_feat, kernel_size=3, padding=1, bias=bias),
            act
        )
        self.shallow_extract_r = nn.Sequential(
            nn.Conv2d(in_channels, n_feat, kernel_size=3, padding=1, bias=bias),
            act
        )

        # 2. 密集融合块 (融合深层语义 + 浅层纹理)
        # 输入通道数是 n_feat (深层) + n_feat (浅层) = 2*n_feat
        self.dense_fusion_b = nn.Sequential(
            nn.Conv2d(n_feat * 2, n_feat, kernel_size=3, padding=1, bias=bias),
            act,
            nn.Conv2d(n_feat, n_feat, kernel_size=3, padding=1, bias=bias),
            act
        )
        self.dense_fusion_r = nn.Sequential(
            nn.Conv2d(n_feat * 2, n_feat, kernel_size=3, padding=1, bias=bias),
            act,
            nn.Conv2d(n_feat, n_feat, kernel_size=3, padding=1, bias=bias),
            act
        )

        # 3. 最终重建卷积 (输出背景图和雨层图)
        self.recon_B = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, kernel_size=3, padding=1, bias=bias),
            act,
            nn.Conv2d(n_feat, 3, kernel_size=3, padding=1, bias=bias),
        )

        self.recon_R = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, kernel_size=3, padding=1, bias=bias),
            act,
            nn.Conv2d(n_feat, 3, kernel_size=3, padding=1, bias=bias),
        )

    def forward(self, x_deep, x_rain, x_original_input):
        """
        x_deep: 来自前级网络的深层特征 [B, n_feat, H, W]
        x_original_input: 原始输入图像 [B, 3, H, W]
        """
        # 提取原始输入的浅层高频特征
        x_shallow_b = self.shallow_extract_b(x_original_input)
        x_shallow_r = self.shallow_extract_r(x_original_input)

        # 拼接：深层语义 + 浅层纹理
        x_cat_b = torch.cat([x_deep, x_shallow_b], dim=1)
        x_cat_r = torch.cat([x_rain, x_shallow_r], dim=1)

        # 密集融合并添加残差连接 (防止梯度消失，保留原始信息)
        x_fused_b = self.dense_fusion_b(x_cat_b) + x_deep
        x_fused_r = self.dense_fusion_r(x_cat_r) + x_rain

        # 重建输出
        img_B = self.recon_B(x_fused_b)
        img_R = self.recon_R(x_fused_r)

        # 返回：背景图，雨层图，合成图 (B+R)
        return img_B, img_R, img_B + img_R