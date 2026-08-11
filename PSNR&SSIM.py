import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import os
from tqdm import tqdm


def evaluate_dataset(gt_dir, pred_dir, save_result=True):
    # 获取文件名列表
    gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith(('png', 'jpg', 'jpeg'))])
    pred_files = sorted([f for f in os.listdir(pred_dir) if f.endswith(('png', 'jpg', 'jpeg'))])

    assert len(gt_files) == len(pred_files), "真值图和结果图数量不一致！"
    print(f"共检测到 {len(gt_files)} 张图像")

    psnr_list = []
    ssim_list = []

    # 逐张测评
    for gt_name, pred_name in tqdm(zip(gt_files, pred_files), total=len(gt_files)):
        gt_path = os.path.join(gt_dir, gt_name)
        pred_path = os.path.join(pred_dir, pred_name)

        # 读取
        gt = cv2.imread(gt_path)
        pred = cv2.imread(pred_path)

        # 尺寸对齐
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

        # ---------------------- YCbCr Y 通道计算 ----------------------
        # 转换到 YCbCr 色彩空间，提取 Y（亮度）通道
        gt_y = cv2.cvtColor(gt, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        pred_y = cv2.cvtColor(pred, cv2.COLOR_BGR2YCrCb)[:, :, 0]

        # PSNR：Y 通道计算
        psnr = peak_signal_noise_ratio(gt_y, pred_y)

        # SSIM：Y 通道计算
        ssim = structural_similarity(gt_y, pred_y)
        # --------------------------------------------------------------

        psnr_list.append(psnr)
        ssim_list.append(ssim)

    # 计算平均值
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)

    # 输出
    print("\n" + "=" * 50)
    print("          数据集测评结果")
    print("=" * 50)
    print(f"平均 PSNR: {avg_psnr:.4f} dB")
    print(f"平均 SSIM: {avg_ssim:.4f}")
    print("=" * 50)
    return avg_psnr, avg_ssim


if __name__ == "__main__":
    GT_DIR = "./DataSets/test/Rain100H/target"  # 清晰真值图文件夹
    PRED_DIR = "Train&Test/TestResults/Rain100H4ModelTB"  # 去雨结果图文件夹
    evaluate_dataset(GT_DIR, PRED_DIR)