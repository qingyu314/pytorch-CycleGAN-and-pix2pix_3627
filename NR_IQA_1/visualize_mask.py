import os
import torch
import numpy as np
import cv2
from PIL import Image

# 导入你现有的工厂类
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def generate_bottom_k_overlay(original_img_np, feature_matrix, k_ratio=0.3, alpha=0.5, color_rgb=(255, 0, 0)):
    """
    核心功能：计算 Bottom-K 掩码，并将其以半透明颜色叠加在目标图上。
    :param original_img_np: 目标图像 (H, W, 3) numpy 数组 (RGB格式)
    :param feature_matrix: 判别器 D_B 输出的特征矩阵 (h, w) numpy 数组
    :param k_ratio: 提取比例 (如 0.3 代表提取最低的 30%)
    :param alpha: 掩码的透明度 (0.0 完全透明, 1.0 完全不透明)
    :param color_rgb: 掩码的颜色，默认 (255, 0, 0) 纯红色
    """
    threshold = np.percentile(feature_matrix, k_ratio * 100)
    binary_mask = (feature_matrix <= threshold).astype(np.float32)
    
    h, w = original_img_np.shape[:2]
    # 使用 INTER_CUBIC 平滑放大掩码
    resized_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_CUBIC)
    resized_mask = (resized_mask > 0.5).astype(np.uint8)
    
    overlay_img = original_img_np.copy()
    color_layer = np.zeros_like(original_img_np)
    color_layer[:] = color_rgb
    
    mask_indices = resized_mask == 1
    overlay_img[mask_indices] = cv2.addWeighted(
        original_img_np[mask_indices], 1 - alpha, 
        color_layer[mask_indices], alpha, 0
    ).squeeze()
    
    return overlay_img

def main():
    # ==========================================================
    # 1. 参数配置 (根据你的实际路径修改)
    # ==========================================================
    checkpoints_dir = './checkpoints/multi_usdata2'  # 模型权重目录
    
    # 【新增】同时输入伪影图和修复图的路径
    artifact_image_path = '/data0/users/xiazhendong/LQW/preprocessor_cyclegan/OneForTest/IMG_20220413154054_0160_cropped.png'
    restored_image_path = '/data0/users/xiazhendong/LQW/preprocessor_cyclegan/OneForTest/multi_usdata2/test_latest/images/IMG_20220413154054_0160_cropped_fake.png' # 请替换为真实的修复图路径
    
    save_dir = './paper_figures'                     # 输出目录
    os.makedirs(save_dir, exist_ok=True)
    
    k_ratio = 0.3 
    alpha_artifact = 0.5  # 伪影图上的掩码透明度
    alpha_restored = 0.2  # 修复图上的掩码透明度 (更透明一点)
    
    # 动态生成输出文件名
    base_name = os.path.basename(artifact_image_path)
    name_without_ext, ext = os.path.splitext(base_name)
    save_path_artifact = os.path.join(save_dir, f"{name_without_ext}_mask_artifact_k{k_ratio}{ext}")
    save_path_restored = os.path.join(save_dir, f"{name_without_ext}_mask_restored_k{k_ratio}{ext}")

    # ==========================================================
    # 2. 初始化模型
    # ==========================================================
    print(">> 正在加载生成器 G_A 和判别器 D_B...")
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    preprocessor = DataPreprocessorFactory.get_preprocessor(input_nc=1)
    
    model_GA_path = os.path.join(checkpoints_dir, 'latest_net_G_A.pth')
    model_DB_path = os.path.join(checkpoints_dir, 'latest_net_D_B.pth')
    
    netG_A = ModelFactory.create_G_model('resnet_9blocks', model_GA_path, device, 1).to(device).eval()
    netD_B = ModelFactory.create_D_model('basic', model_DB_path, device, 1, 64, 3).to(device).eval()

    # ==========================================================
    # 3. 前向传播提取特征 (仅使用伪影图提取特征矩阵)
    # ==========================================================
    print(f">> 正在处理图像并提取 {k_ratio*100}% Bottom-K 掩码...")
    img_tensor = DataPreprocessorFactory.load_and_process(artifact_image_path, preprocessor).to(device)
    
    with torch.no_grad():
        fake_B_tensor = netG_A(img_tensor)
        d_out = netD_B(fake_B_tensor)
        if isinstance(d_out, list):
            d_out = d_out[-1] 
        feature_matrix = d_out.squeeze().cpu().numpy()

    # ==========================================================
    # 4. 图像后处理与叠加掩码
    # ==========================================================
    # 4.1 处理伪影原图 (张量转 RGB Numpy)
    artifact_img_np = img_tensor.data[0].cpu().float().numpy()
    artifact_img_np = (np.transpose(artifact_img_np, (1, 2, 0)) + 1) / 2.0 * 255.0
    artifact_img_np = np.clip(artifact_img_np, 0, 255).astype(np.uint8)
    if artifact_img_np.shape[2] == 1:
        artifact_img_np = np.repeat(artifact_img_np, 3, axis=2)

    # 4.2 加载修复图 (直接读取为 RGB Numpy)
    if not os.path.exists(restored_image_path):
        raise FileNotFoundError(f"找不到修复图: {restored_image_path}")
    restored_pil = Image.open(restored_image_path).convert('RGB')
    restored_img_np = np.array(restored_pil)
    
    # 确保修复图的尺寸与伪影图一致，防止叠加掩码时报错
    h, w = artifact_img_np.shape[:2]
    if restored_img_np.shape[:2] != (h, w):
        restored_img_np = cv2.resize(restored_img_np, (w, h), interpolation=cv2.INTER_CUBIC)

    # 4.3 分别生成覆盖图 (共用同一个 feature_matrix，但 alpha 不同)
    overlay_artifact = generate_bottom_k_overlay(
        original_img_np=artifact_img_np, 
        feature_matrix=feature_matrix, 
        k_ratio=k_ratio, 
        alpha=alpha_artifact,  # 0.5
        color_rgb=(255, 0, 0)
    )
    
    overlay_restored = generate_bottom_k_overlay(
        original_img_np=restored_img_np, 
        feature_matrix=feature_matrix, 
        k_ratio=k_ratio, 
        alpha=alpha_restored,  # 0.2 更透明
        color_rgb=(255, 0, 0)
    )

    # ==========================================================
    # 5. 保存结果
    # ==========================================================
    Image.fromarray(overlay_artifact).save(save_path_artifact)
    Image.fromarray(overlay_restored).save(save_path_restored)
    
    print(f"✅ 伪影掩码图已保存至: {save_path_artifact}")
    print(f"✅ 修复掩码图已保存至: {save_path_restored}")

if __name__ == '__main__':
    main()