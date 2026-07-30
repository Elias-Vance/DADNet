# =============== 新增文件: Train&Test/losses_advanced.py ===============
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft


class FFTLoss(nn.Module):
    """频域损失 —— 强迫模型学习全局结构（雨纹有特定频谱特征）"""
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        # 计算 2D FFT 的幅值谱
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')
        # 幅值差异
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)
        # L1 on magnitude
        return F.l1_loss(pred_mag, target_mag)


class MultiScaleGradientLoss(nn.Module):
    """多尺度梯度损失 —— 更好地恢复边缘和高频纹理"""
    def __init__(self, scales=3):
        super().__init__()
        self.scales = scales
        # Sobel 核
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('kernel_x', kernel_x)
        self.register_buffer('kernel_y', kernel_y)

    def _gradient(self, img):
        # img: B, C, H, W
        B, C, H, W = img.shape
        img_reshaped = img.view(B * C, 1, H, W)
        kernel_x = self.kernel_x.to(img.device)
        kernel_y = self.kernel_y.to(img.device)
        gx = F.conv2d(img_reshaped, kernel_x, padding=1)
        gy = F.conv2d(img_reshaped, kernel_y, padding=1)
        return torch.sqrt(gx**2 + gy**2 + 1e-8)

    def forward(self, pred, target):
        loss = 0
        for s in range(self.scales):
            if s > 0:
                pred = F.avg_pool2d(pred, 2)
                target = F.avg_pool2d(target, 2)
            grad_pred = self._gradient(pred)
            grad_target = self._gradient(target)
            loss += F.l1_loss(grad_pred, grad_target)
        return loss / self.scales


class ContrastiveRainLoss(nn.Module):
    """对比损失 —— 拉近去雨图和目标图，推远雨图和背景图"""
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, pred_bg, target, pred_rain):
        # pred_bg: 模型输出的背景图
        # target: GT 干净图
        # pred_rain: 模型输出的重建雨图
        B = pred_bg.shape[0]
        # Flatten to vectors
        bg_vec = F.normalize(pred_bg.view(B, -1), dim=1)
        target_vec = F.normalize(target.view(B, -1), dim=1)
        rain_vec = F.normalize(pred_rain.view(B, -1), dim=1)

        # 正样本对：bg 和 target 应相似
        pos_sim = (bg_vec * target_vec).sum(dim=1) / self.temperature
        # 负样本对：rain 和 target 应远离
        neg_sim = (rain_vec * target_vec).sum(dim=1) / self.temperature

        # InfoNCE-like
        loss = -pos_sim.mean() + torch.logsumexp(torch.stack([pos_sim, neg_sim], dim=1), dim=1).mean()
        return loss


class CombinedLoss(nn.Module):
    """组合损失 —— 推荐权重配置"""
    def __init__(self, config=None):
        super().__init__()
        self.char_loss = nn.SmoothL1Loss(beta=0.1)  # 替代 Charbonnier
        self.edge_loss = MultiScaleGradientLoss(scales=3)
        self.fft_loss = FFTLoss()
        self.contrast_loss = ContrastiveRainLoss()
        self.ssim_loss = None  # 通过外部 SSIM 模块传入

        # 权重配置
        self.w_char = 1.0
        self.w_edge = 0.5
        self.w_fft = 0.1
        self.w_contrast = 0.05
        self.w_ssim = 0.2

    def forward(self, restored, target, input_img, ssim_module=None):
        bg_pred = restored[0]     # 去雨背景
        rain_recon = restored[1]  # 雨层图
        rain_pred = restored[2]  # 重建雨图

        loss_char = self.char_loss(bg_pred, target)
        loss_edge = self.edge_loss(bg_pred, target)
        loss_fft = self.fft_loss(bg_pred, target)
        loss_contrast = self.contrast_loss(bg_pred, target, rain_pred)

        # 重建一致性：原始雨图 ≈ 去雨背景 + 雨层图
        loss_recon = self.char_loss(rain_pred, input_img)

        total = (self.w_char * loss_char +
                 self.w_edge * loss_edge +
                 self.w_fft * loss_fft +
                 self.w_contrast * loss_contrast +
                 0.1 * loss_recon)

        if ssim_module is not None:
            ssim_val = ssim_module(bg_pred, target)
            total += self.w_ssim * (1.0 - ssim_val)

        return total, {
            'char': loss_char.item(),
            'edge': loss_edge.item(),
            'fft': loss_fft.item(),
            'contrast': loss_contrast.item(),
            'recon': loss_recon.item(),
        }
