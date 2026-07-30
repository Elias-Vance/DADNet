"""
the final implement of Multi-Scale Fusion and Decomposition Network for Single Image Deraining
"""

import torch
import torch.nn as nn
from einops import rearrange
from Model.Restormer_block import RestormerBlock
from Model.RRB import RRB
from Model.CSALayer_B import DynamicCSALayer_B
from Model.CSALayer_R import CSALayer_R


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(normalized_shape=dim, eps=1e-6)

    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = super().forward(x)
        x = rearrange(x, 'b h w c -> b c h w')
        return x.contiguous()

def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):  # 不改变size的conv
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride)


def st_conv(in_channels, out_channels, kernel_size, bias=False, stride=2):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias, stride=stride)


##########################################################################
class depthwise_separable_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(depthwise_separable_conv, self).__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.depth_conv = nn.Conv2d(ch_in, ch_in, kernel_size=3, padding=1, groups=ch_in)
        self.point_conv = nn.Conv2d(ch_in, ch_out, kernel_size=1)

    def forward(self, x):
        x = self.depth_conv(x)
        x = self.point_conv(x)
        return x


##########################################################################
# Channel Attention Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


##########################################################################
# S2FB
class S2FB_2_B(nn.Module):
    def __init__(self, n_feat, reduction, bias, act):
        super(S2FB_2_B, self).__init__()
        self.DSC = depthwise_separable_conv(n_feat * 2, n_feat)
        self.CA_fea = DynamicCSALayer_B(n_feat, reduction, bias=bias)

    def forward(self, x1, x2):
        FEA_1 = self.DSC(torch.cat((x1, x2), 1))
        res = self.CA_fea(FEA_1) + x1
        return res


class S2FB_2_R(nn.Module):
    def __init__(self, n_feat, reduction, bias, act):
        super(S2FB_2_R, self).__init__()
        self.DSC = depthwise_separable_conv(n_feat * 2, n_feat)
        self.CA_fea = CSALayer_R(n_feat, reduction, bias=bias)

    def forward(self, x1, x2):
        FEA_1 = self.DSC(torch.cat((x1, x2), 1))
        res = self.CA_fea(FEA_1) + x1
        return res


##########################################################################
# Enhanced Channel Attention Block with DSC (ECAB with dsc)
# 用于背景图的通道注意力模块
class CAB_dsc_B(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, bias, act):
        super(CAB_dsc_B, self).__init__()
        modules_body = [depthwise_separable_conv(n_feat, n_feat),
                        act,
                        depthwise_separable_conv(n_feat, n_feat)]

        self.CSA = DynamicCSALayer_B(n_feat, reduction, bias=bias)
        self.body = nn.Sequential(*modules_body)
        self.S2FB2 = S2FB_2_B(n_feat, reduction, bias=bias, act=act)

    def forward(self, x):
        res = self.body(x)
        res = self.CSA(res)
        res = self.S2FB2(res, x)
        # res += x
        return res


# 用于雨图的通道注意力模块（增加了四个方向的条带卷积的空间注意力）
class CAB_dsc_R(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, bias, act):
        super(CAB_dsc_R, self).__init__()
        modules_body = [depthwise_separable_conv(n_feat, n_feat),
                        act,
                        depthwise_separable_conv(n_feat, n_feat)]

        self.CA = CSALayer_R(n_feat, reduction, bias=bias)
        self.body = nn.Sequential(*modules_body)
        self.S2FB2 = S2FB_2_R(n_feat, reduction, bias=bias, act=act)

    def forward(self, x):
        res = self.body(x)
        res = self.CA(res)
        res = self.S2FB2(res, x)
        # res += x
        return res


##########################################################################
# Long Feature Selection and Fusion Block (LFSFB)
class LFSFB(nn.Module):
    def __init__(self, n_feat, kernel_size, act, bias):
        super(LFSFB, self).__init__()
        self.FS = nn.Conv2d(n_feat, n_feat, kernel_size=1, stride=1, padding=0, bias=False)
        self.act1 = act
        self.FFU = nn.ConvTranspose2d(n_feat, n_feat, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False)
        self.act2 = act

    def forward(self, x1, x2):
        res = self.act1(self.FS(x1))
        res_out = self.act2(self.FFU(x2 + res))
        return res_out


##########################################################################
class Decouple(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(Decouple, self).__init__()

        # 共享的浅层特征提取
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

        # 自适应分流：学习如何将共享特征分配到 B 和 R
        self.gate_B = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, groups=embed_dim),
            nn.Sigmoid()
        )
        self.gate_R = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, groups=embed_dim),
            nn.Sigmoid()
        )
        self.refine_B = depthwise_separable_conv(embed_dim, embed_dim)
        self.refine_R = depthwise_separable_conv(embed_dim, embed_dim)

    def forward(self, x):
        x_fea = self.proj(x)
        # 用门控机制从共享特征中提取两路
        b_fea = self.refine_B(x_fea * self.gate_B(x_fea))
        r_fea = self.refine_R(x_fea * self.gate_R(x_fea))
        return [b_fea, r_fea]


##########################################################################
# Resizing modules
class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels, s_factor):
        super(DownSample, self).__init__()
        # 调用: s_factor=0.5 -> pool_size=2; s_factor=0.25 -> pool_size=4
        pool_size = int(round(1.0 / s_factor))

        # 共享池化层: AvgPool具备抗混叠特性，且B/R分支空间操作完全一致
        self.pool = nn.AvgPool2d(kernel_size=pool_size, stride=pool_size)

        # 独立1x1卷积: B和R语义不同，必须使用独立权重进行通道变换
        self.conv_B = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                stride=1, padding=0, bias=False)
        self.conv_R = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                stride=1, padding=0, bias=False)

    def forward(self, x_B, x_R):
        # 严格执行: 先抗混叠下采样，再通道变换
        return [self.conv_B(self.pool(x_B)), self.conv_R(self.pool(x_R))]

class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, s_factor):
        super(UpSample, self).__init__()
        self.up_B = nn.Sequential(nn.Upsample(scale_factor=s_factor, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
        self.up_R = nn.Sequential(nn.Upsample(scale_factor=s_factor, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False))

    def forward(self, x_B, x_R):
        return [self.up_B(x_B), self.up_R(x_R)]

##########################################################################
# Directional Strip Gate: 方向感知的跨分支门控 (四方向版)
class DirectionalStripGate(nn.Module):
    """
    用「对方分支」的特征生成一张 0~1 的跨调制掩码, 用于定位需要交换的成分.
    相比原始 CRB 仅用 1x1 卷积(感受野=1, 只能通道混合), 本模块显式建模:
      1) 逐点通道映射 (point)          —— 保留原版的通道相关性;
      2) 四方向条带卷积 (0/90/45/135°) —— 真实降雨多为斜向, 仅 H/V 会漏掉斜向雨纹,
         故除水平/垂直条带外, 再用 k x k depthwise + 对角掩码得到两条对角条带;
      3) 全局通道注意力 (chan)         —— 提供全局语义, 决定哪些通道整体需要交换.
    最终掩码 = sigmoid(四方向局部上下文) * 全局通道门控, 兼具方向/空间/通道自适应.
    """
    def __init__(self, n_feat, strip=7):
        super(DirectionalStripGate, self).__init__()
        self.point = nn.Conv2d(n_feat, n_feat, 1, bias=False)
        # 轴向条带: 0° / 90°
        self.strip_h = nn.Conv2d(n_feat, n_feat, (1, strip), padding=(0, strip // 2),
                                 groups=n_feat, bias=False)
        self.strip_v = nn.Conv2d(n_feat, n_feat, (strip, 1), padding=(strip // 2, 0),
                                 groups=n_feat, bias=False)
        # 对角条带: 45° / 135° (k x k depthwise, 前向时乘对角掩码仅保留对角线上的抽头)
        self.strip_d1 = nn.Conv2d(n_feat, n_feat, strip, padding=strip // 2, groups=n_feat, bias=False)  # ↘ 主对角
        self.strip_d2 = nn.Conv2d(n_feat, n_feat, strip, padding=strip // 2, groups=n_feat, bias=False)  # ↗ 反对角
        eye = torch.eye(strip)
        self.register_buffer('mask_d1', eye.view(1, 1, strip, strip))
        self.register_buffer('mask_d2', torch.flip(eye, dims=[1]).view(1, 1, strip, strip))
        self.pad = strip // 2

        self.chan = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(n_feat, n_feat, 1, bias=False),
            nn.Sigmoid())

    def forward(self, x):
        g = x.shape[1]
        d1 = nn.functional.conv2d(x, self.strip_d1.weight * self.mask_d1, padding=self.pad, groups=g)  # ↘
        d2 = nn.functional.conv2d(x, self.strip_d2.weight * self.mask_d2, padding=self.pad, groups=g)  # ↗
        spatial = self.point(x) + self.strip_h(x) + self.strip_v(x) + d1 + d2   # 四方向局部上下文
        return torch.sigmoid(spatial) * self.chan(x)                            # 方向门控 x 全局通道门控


# Isotropic Gate: 无方向偏置的门控
class IsotropicGate(nn.Module):
    """
    与 DirectionalStripGate 对称使用, 但不引入方向先验.
    用于在雨纹分支 R 内部定位误含的背景细节: 这些边缘/纹理是任意朝向的,
    若用条带卷积会引入方向偏置, 故改用方形 depthwise 卷积(各向同性感受野)
    + 逐点通道映射 + 全局通道注意力, 生成 0~1 的调制掩码.
    """
    def __init__(self, n_feat, ksize=5):
        super(IsotropicGate, self).__init__()
        self.point = nn.Conv2d(n_feat, n_feat, 1, bias=False)
        self.dwconv = nn.Conv2d(n_feat, n_feat, ksize, padding=ksize // 2,
                                groups=n_feat, bias=False)   # 方形各向同性感受野
        self.chan = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(n_feat, n_feat, 1, bias=False),
            nn.Sigmoid())

    def forward(self, x):
        spatial = self.point(x) + self.dwconv(x)         # 无方向偏置的局部上下文
        return torch.sigmoid(spatial) * self.chan(x)     # 空间门控 x 全局通道门控


# Coupled Representation Block (CRB) —— 创新版 D-CRB (Dynamic Coupled Representation Block)
class CRB(nn.Module):
    """
    在原始 CRB「双向解耦交换」思想 (体现 O = B + R 的加性物理先验) 之上做三点创新:
      创新1  非对称自门控 (先验与待检出的污染结构匹配):
             gate_BTOR 用 DirectionalStripGate, 在 B 内以方向先验检出细长雨纹残留;
             gate_RTOB 用 IsotropicGate, 在 R 内以各向同性先验检出任意朝向的背景细节;
             即"要找什么就用匹配其结构的检测器, 并在该成分所在的分支内查找", 取代原版 1x1 门控.
      创新2  空间自适应耦合强度 (coupling):
             由 B、R 的联合特征动态预测每个位置/通道的交换比例 alpha(0~1),
             取代原版全局 per-channel 标量 fuse_weight —— 实现"雨大处多解耦, 干净处少扰动".
      创新3  残差缩放 (gamma, LayerScale 思想):
             交换作为残差修正注入主干, 保证初期训练稳定且主特征路径畅通.
    接口与原版一致: forward(xB_res, xR_res) -> [xb, xr].
    """
    def __init__(self, n_feat, strip=7):
        super(CRB, self).__init__()

        self.norm_B = LayerNorm2d(n_feat)
        self.norm_R = LayerNorm2d(n_feat)

        # 创新1: 非对称自门控 (各分支用与目标污染结构匹配的先验, 在自身特征内检出待交换成分)
        self.gate_BTOR = DirectionalStripGate(n_feat, strip)  # 在 B 内用方向先验检出雨纹残留
        self.gate_RTOB = IsotropicGate(n_feat)                # 在 R 内用各向同性先验检出背景细节

        # 创新2: 空间自适应耦合强度 (由 B、R 联合特征预测, 两路各一张调制图)
        self.coupling = nn.Sequential(
            nn.Conv2d(n_feat * 2, n_feat, 1, bias=False),
            nn.PReLU(),
            nn.Conv2d(n_feat, n_feat * 2, 3, padding=1, bias=False),
            nn.Sigmoid())

        # 创新3: 残差缩放, 稳定训练 (可学习, 初始化对齐原版量级)
        self.gamma_B = nn.Parameter(torch.ones(1, n_feat, 1, 1) * 0.5)
        self.gamma_R = nn.Parameter(torch.ones(1, n_feat, 1, 1) * 0.5)

    def forward(self, xB_res, xR_res):
        xB_norm = self.norm_B(xB_res)
        xR_norm = self.norm_R(xR_res)

        # 空间自适应耦合强度: 联合两分支共同决策各处交换比例
        alpha = self.coupling(torch.cat([xB_norm, xR_norm], dim=1))
        alpha_btor, alpha_rtob = torch.chunk(alpha, 2, dim=1)

        # 非对称自门控 + 空间自适应强度: 各分支在自身特征内检出待交换的污染成分
        res_BTOR = xB_res * self.gate_BTOR(xB_norm) * alpha_btor   # 在 B 内用方向先验检出雨纹残留
        res_RTOB = xR_res * self.gate_RTOB(xR_norm) * alpha_rtob   # 在 R 内用各向同性检出背景细节

        # 物理一致的对称交换 (从自身移除污染, 补入对方还原的成分) + 残差缩放
        xb = xB_res + self.gamma_B * (res_RTOB - res_BTOR)
        xr = xR_res + self.gamma_R * (res_BTOR - res_RTOB)

        return [xb, xr]
        # return [xb, xr, res_BTOR, res_RTOB]


# FEB + CRB
class DCRM(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, num_rb):
        super(DCRM, self).__init__()

        heads = 2
        ffn_expansion_factor = 2.66
        LayerNorm_type = 'WithBias'  # Other option 'BiasFree'
        num_RB = num_rb  # number of Restormer Blocks
        self.CAB_r = CAB_dsc_R(n_feat, kernel_size, reduction, bias=bias, act=act)
        self.CAB_b = CAB_dsc_B(n_feat, kernel_size, reduction, bias=bias, act=act)
        self.down_R = st_conv(n_feat, n_feat, kernel_size, bias=bias)
        self.act1 = act
        modules_body = [
            RestormerBlock(dim=n_feat, num_heads=heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                           LayerNorm_type=LayerNorm_type) for _ in range(num_RB)]
        self.body = nn.Sequential(*modules_body)

        self.lfsfb = LFSFB(n_feat, kernel_size, act, bias)
        self.CRB = CRB(n_feat)

    def forward(self, x):
        xB = x[0]
        xR = x[1]
        res_down_R = self.act1(self.down_R(xR))
        res_R = self.body(res_down_R)
        lfsfb_out = self.lfsfb(res_down_R, res_R)
        # 确保尺寸匹配
        if lfsfb_out.shape[2:] != xR.shape[2:]:
            lfsfb_out = nn.functional.interpolate(lfsfb_out, size=xR.shape[2:], mode='bilinear', align_corners=False)

        xR_res = self.CAB_r(xR) + lfsfb_out

        xB_res = self.CAB_b(xB)

        x = self.CRB(xB_res, xR_res)

        return x

##########################################################################
class HPCNet(nn.Module):
    def __init__(self, in_c=3, out_c=3, n_feat=48, kernel_size=3, reduction=4, num_tb=4, bias=False):
        super(HPCNet, self).__init__()

        act = nn.PReLU()
        self.model = MODEL(in_c, out_c, n_feat, kernel_size, reduction, act, bias, num_tb)

    def forward(self, x_img):  # b,c,h,w
        imitation, streak, rain_out = self.model(x_img)
        return [imitation, streak, rain_out]


#############################################################################
class MODEL(nn.Module):
    def __init__(self, in_c, out_c, n_feat, kernel_size, reduction, act, bias, num_tb):
        super(MODEL, self).__init__()

        # 1. 输入嵌入 (PatchEmbed)
        # 注意：原代码 PatchEmbed 默认 embed_dim=n_feat
        self.patch_embed = Decouple(in_c, n_feat)

        # 2. 下采样模块 (通道数翻倍策略)
        # Level 0: n_feat (e.g., 48)
        # Level 1: 2*n_feat (e.g., 96)
        # Level 2: 4*n_feat (e.g., 192)
        self.down0_1 = DownSample(n_feat, n_feat * 2, 0.5)  # H/2, W/2, C*2
        self.down0_2 = DownSample(n_feat, n_feat * 4, 0.25)  # H/4, W/4, C*4

        # 3. 多尺度处理模块 (HRM) - 通道数需对应
        # num_rb: 原代码 L0用8个, L1/L2用4个
        self.crb_0 = DCRM(n_feat, kernel_size, reduction, act, bias, 8)
        self.crb_1 = DCRM(n_feat * 2, kernel_size, reduction, act, bias, 4)
        self.crb_2 = DCRM(n_feat * 4, kernel_size, reduction, act, bias, 4)

        # 4. 上采样模块 (恢复通道数到 n_feat)
        # Level 2 (4C) -> Level 1 (1C) : scale_factor=4 (直接回到原图大小)
        # Level 1 (2C) -> Level 0 (1C) : scale_factor=2 (直接回到原图大小)
        # 原代码逻辑是并行上采样到原图大小，然后 Cat
        self.up1_0 = UpSample(n_feat * 2, n_feat, 2)  # From Level 1 to Original Size
        self.up2_0 = UpSample(n_feat * 4, n_feat, 4)  # From Level 2 to Original Size

        # 5. 特征融合 (Cat + 1x1 Conv)
        # 输入通道: n_feat (L0) + n_feat (L1_up) + n_feat (L2_up) = 3 * n_feat
        self.point_conv_B = nn.Conv2d(n_feat * 3, n_feat, kernel_size=1, bias=bias)
        self.point_conv_R = nn.Conv2d(n_feat * 3, n_feat, kernel_size=1, bias=bias)

        # 6. 深层精炼 (crb_3)
        # 原代码使用 3 个 HRM，通道数为 n_feat
        self.crb_3 = nn.Sequential(
            *[DCRM(n_feat, kernel_size, reduction, act, bias, 4) for _ in range(3)])

        # 7. 【关键修改】重建模块替换为 SR_RRB
        # 原代码是 self.rrb = RRB(...)
        # 新代码：传入 in_channels=3 以接收原始图像
        self.rrb = RRB(n_feat, kernel_size, act, bias, in_channels=3)

    def forward(self, x):
        """
        x: [B, 3, H, W] 原始输入图像
        """
        # --- 1. 浅层特征提取与分流 ---
        # 返回: [B_fea, R_fea], 形状均为 [B, n_feat, H, W]
        B_fea, R_fea = self.patch_embed(x)

        # --- 2. Level 0 处理 (原始尺度) ---
        # 输入: [B, n_feat, H, W]
        out_B_0, out_R_0 = self.crb_0([B_fea, R_fea])

        # --- 3. Level 1 处理 (0.5x) ---
        # 下采样: [B, n_feat, H, W] -> [B, 2*n_feat, H/2, W/2]
        # 注意：原代码这里有个逻辑陷阱，它是对 B_fea/R_fea 下采样，还是对 out_B_0 下采样？
        # 检查原文件第 252 行：self.down0_1(B_fea, R_fea)。
        # 这意味着它是从浅层特征直接分叉下采样，而不是从 crb_0 的输出下采样。
        # 这是一个 "U-Net like" 结构还是 "FPN like"?
        # 原代码逻辑：PatchEmbed -> Split -> (CRB0) AND (Down->CRB1) AND (Down->CRB2)
        # 这是一个并行多分支结构，而不是串行金字塔。
        B_down_1, R_down_1 = self.down0_1(B_fea, R_fea)
        out_B_1, out_R_1 = self.crb_1([B_down_1, R_down_1])

        # --- 4. Level 2 处理 (0.25x) ---
        # 下采样: [B, n_feat, H, W] -> [B, 4*n_feat, H/4, W/4]
        B_down_2, R_down_2 = self.down0_2(B_fea, R_fea)
        out_B_2, out_R_2 = self.crb_2([B_down_2, R_down_2])

        # --- 5. 并行上采样与融合 ---
        # Level 1 上采样: [B, 2*n_feat, H/2, W/2] -> [B, n_feat, H, W]
        # 注意：UpSample 接收两个参数 (B, R)，返回两个
        up_B_1, up_R_1 = self.up1_0(out_B_1, out_R_1)

        # Level 2 上采样: [B, 4*n_feat, H/4, W/4] -> [B, n_feat, H, W]
        up_B_2, up_R_2 = self.up2_0(out_B_2, out_R_2)

        # 尺寸对齐保护 (防止插值误差)
        target_size = out_B_0.shape[2:]
        if up_B_1.shape[2:] != target_size:
            up_B_1 = nn.functional.interpolate(up_B_1, size=target_size, mode='bilinear', align_corners=False)
            up_R_1 = nn.functional.interpolate(up_R_1, size=target_size, mode='bilinear', align_corners=False)
        if up_B_2.shape[2:] != target_size:
            up_B_2 = nn.functional.interpolate(up_B_2, size=target_size, mode='bilinear', align_corners=False)
            up_R_2 = nn.functional.interpolate(up_R_2, size=target_size, mode='bilinear', align_corners=False)

        # 拼接 (Cat): [B, 3*n_feat, H, W]
        B_cat = torch.cat([out_B_0, up_B_1, up_B_2], dim=1)
        R_cat = torch.cat([out_R_0, up_R_1, up_R_2], dim=1)

        # 通道压缩: [B, 3*n_feat, H, W] -> [B, n_feat, H, W]
        B_fuse = self.point_conv_B(B_cat)
        R_fuse = self.point_conv_R(R_cat)

        # --- 6. 深层精炼 ---
        refined_B, refined_R = self.crb_3([B_fuse, R_fuse])

        # --- 7. 【关键修改】重建 ---
        # 调用新的 SR_RRB
        # 参数 1: refined_B (去雨后的深层特征)
        # 参数 2: x (原始输入图像，用于高频细节补偿)
        img_B, streak, img_R = self.rrb(refined_B, refined_R, x)

        return img_B, streak, img_R
