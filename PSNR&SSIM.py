import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import os
from tqdm import tqdm


def evaluate_dataset(gt_dir, pred_dir, save_result=True):
    """
    批量测评数据集，规则和你给的代码完全一致：
    PSNR = 彩色图直接计算
    SSIM = 灰度图计算
    """
    # 获取文件名列表（自动排序）
    gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith(('png', 'jpg', 'jpeg'))])
    pred_files = sorted([f for f in os.listdir(pred_dir) if f.endswith(('png', 'jpg', 'jpeg'))])

    assert len(gt_files) == len(pred_files), "真值图和结果图数量不一致！"
    print(f"共检测到 {len(gt_files)} 张图像")

    psnr_list = []
    ssim_list = []
    """
    # 逐张测评
    for gt_name, pred_name in tqdm(zip(gt_files, pred_files), total=len(gt_files)):
        gt_path = os.path.join(gt_dir, gt_name)
        pred_path = os.path.join(pred_dir, pred_name)

        # 读取
        gt = cv2.imread(gt_path)
        pred = cv2.imread(pred_path)

        # 尺寸对齐（和你代码一致）
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

        # ---------------------- 完全和你代码一样的计算方式 ----------------------
        # PSNR：直接彩色图计算
        psnr = peak_signal_noise_ratio(gt, pred)

        # SSIM：灰度图计算
        gt_gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        pred_gray = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY)
        ssim = structural_similarity(gt_gray, pred_gray)
        # ----------------------------------------------------------------------

        psnr_list.append(psnr)
        ssim_list.append(ssim)
    """
    # ... existing code ...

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
    """
    # 保存到文件
    if save_result:
        with open("dataset_result.txt", "w", encoding="utf-8") as f:
            f.write("数据集测评结果\n")
            f.write("===========================\n")
            f.write(f"图像数量: {len(gt_files)}\n")
            f.write(f"平均 PSNR: {avg_psnr:.4f} dB\n")
            f.write(f"平均 SSIM: {avg_ssim:.4f}\n")
            f.write("===========================\n")
        print("结果已保存到 dataset_result.txt") 
    """
    return avg_psnr, avg_ssim


if __name__ == "__main__":
    # ====================== 只需要改这两个路径 ======================
    GT_DIR = "./DataSets/test/Rain100H/target"  # 清晰真值图文件夹
    PRED_DIR = "Train&Test/TestResults/Rain100H4ModelTB"  # 去雨结果图文件夹
    # ================================================================

    evaluate_dataset(GT_DIR, PRED_DIR)