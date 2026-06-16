import os
import torch
import numpy as np
import cv2
import scipy.ndimage as ndimage
from PIL import Image
import matplotlib.pyplot as plt

# 导入你现有的工厂类
from model_factory import ModelFactory
from data_factory import DataPreprocessorFactory

def generate_artifact_overlay(original_img_np, feature_matrix, min_area=5, alpha=0.5, color_rgb=(255, 0, 0)):
    """
    核心功能：计算基于连通域面积过滤的伪影掩码，并将其以半透明颜色叠加在目标图上。
    :param original_img_np: 目标图像 (H, W, 3) numpy 数组 (RGB格式)
    :param feature_matrix: 判别器 输出的特征矩阵 (h, w) numpy 数组
    :param min_area: 连通域最小面积阈值 (默认剔除 < 5 的孤立噪点)
    :param alpha: 掩码的透明度 (0.0 完全透明, 1.0 完全不透明)
    :param color_rgb: 掩码的颜色，默认 (255, 0, 0) 纯红色
    """
    # 1. 基础二值化提取伪影候选区 (< 0)
    mask_np = (feature_matrix < 0)
    
    # 2. 连通域分析
    labeled_array, num_features = ndimage.label(mask_np)
    
    # 3. 面积过滤 (剔除孤立噪点)
    valid_mask = np.zeros_like(mask_np, dtype=bool)
    for i in range(1, num_features + 1):
        component_mask = (labeled_array == i)
        if np.sum(component_mask) >= min_area:
            valid_mask |= component_mask
            
    binary_mask = valid_mask.astype(np.float32)
    
    # 4. 将掩码放大至原图尺寸并叠加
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

def save_feature_matrix_visualization(feature_matrix, save_name_base, save_dir):
    """
    将判别器的特征矩阵输出为直观的热力图和 CSV 数值文件。
    """
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 保存为 CSV 文件 (方便查看具体数值)
    csv_path = os.path.join(save_dir, f"{save_name_base}_matrix.csv")
    np.savetxt(csv_path, feature_matrix, fmt='%.4f', delimiter=',')
    
    # 2. 绘制并保存热力图 (Heatmap)
    plt.figure(figsize=(8, 6))
    
    # 使用 coolwarm 颜色映射：蓝色代表负数(伪影)，红色代表正数(真实/清晰)
    # vmin 和 vmax 锁定在 -1 到 1，保证颜色标准的统一
    heatmap = plt.imshow(feature_matrix, cmap='coolwarm', vmin=-1.0, vmax=1.0)
    
    # 添加颜色条和标题
    plt.colorbar(heatmap, label='Discriminator Output')
    plt.title('Feature Matrix Heatmap (< 0 indicates artifact)')
    
    # 隐藏坐标轴
    plt.axis('off')
    
    # 保存图片
    heatmap_path = os.path.join(save_dir, f"{save_name_base}_heatmap.png")
    plt.savefig(heatmap_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    return csv_path, heatmap_path

def main():
    # ==========================================================
    # 1. 参数配置 (根据你的实际路径修改)
    # ==========================================================
    checkpoints_dir = './checkpoints/eyeq'  # 模型权重目录
    
    # 💡 新增：统一设置图像通道数，方便后续修改
    INPUT_NC = 3
    
    # 同时输入伪影图和修复图的路径
    artifact_image_path = '/data0/users/xiazhendong/LQW/pytorch-CycleGAN-and-pix2pix/datasets/EyeQ/testB/86_left.png'
    restored_image_path = '/data0/users/xiazhendong/LQW/pytorch-CycleGAN-and-pix2pix/datasets/EyeQ/testB/86_left.png' 
    
    save_dir = './NR_IQA/mask_img'                     # 输出目录
    os.makedirs(save_dir, exist_ok=True)
    
    min_area = 5          # 连通域最小面积阈值
    alpha_artifact = 0.5  # 伪影图上的掩码透明度
    alpha_restored = 0.2  # 修复图上的掩码透明度 (更透明一点)
    
    # 动态生成输出文件名 (更新了命名后缀)
    base_name = os.path.basename(artifact_image_path)
    name_without_ext, ext = os.path.splitext(base_name)
    save_path_artifact = os.path.join(save_dir, f"{name_without_ext}_mask_artifact_filtered{ext}")
    save_path_restored = os.path.join(save_dir, f"{name_without_ext}_mask_restored_filtered{ext}")

    # ==========================================================
    # 2. 初始化模型
    # ==========================================================
    print(">> 正在加载生成器 G 和判别器...")
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    # 💡 核心修改：预处理器改为 3 通道
    preprocessor = DataPreprocessorFactory.get_preprocessor(input_nc=INPUT_NC)
    
    # 遵循规范加载模型权重
    model_GG_path = os.path.join(checkpoints_dir, 'latest_net_G_A.pth')
    model_DY_path = os.path.join(checkpoints_dir, 'latest_net_D_B.pth')
    
    # 💡 核心修改：生成器和判别器均传入 INPUT_NC (3通道)
    netG_G = ModelFactory.create_G_model('resnet_9blocks', model_GG_path, device, INPUT_NC).to(device).eval()
    netD_Y = ModelFactory.create_D_model('basic', model_DY_path, device, INPUT_NC, 64, 3).to(device).eval()

    # ==========================================================
    # 3. 前向传播提取特征 (仅使用伪影图提取特征矩阵)
    # ==========================================================
    print(f">> 正在处理图像并提取伪影掩码 (排除面积 < {min_area} 的噪点)...")
    img_tensor = DataPreprocessorFactory.load_and_process(artifact_image_path, preprocessor).to(device)
    
    with torch.no_grad():
        fake_Y_tensor = netG_G(img_tensor)
        d_out = netD_Y(fake_Y_tensor)
        if isinstance(d_out, list):
            d_out = d_out[-1] 
        feature_matrix = d_out.squeeze().cpu().numpy()

    print(">> 正在导出特征矩阵数据与热力图...")
    csv_path, heatmap_path = save_feature_matrix_visualization(
        feature_matrix=feature_matrix, 
        save_name_base=name_without_ext, 
        save_dir=save_dir
    )
    print(f"✅ 特征矩阵数值已保存至: {csv_path}")
    print(f"✅ 特征矩阵热力图已保存至: {heatmap_path}")

    # ==========================================================
    # 4. 图像后处理与叠加掩码
    # ==========================================================
    # 4.1 处理伪影原图 (张量转 RGB Numpy)
    artifact_img_np = img_tensor.data[0].cpu().float().numpy()
    artifact_img_np = (np.transpose(artifact_img_np, (1, 2, 0)) + 1) / 2.0 * 255.0
    artifact_img_np = np.clip(artifact_img_np, 0, 255).astype(np.uint8)
    
    # 如果原本是 1 通道，会进行扩展；现在是 3 通道，这个判断会自动跳过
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

    # 4.3 分别生成覆盖图
    overlay_artifact = generate_artifact_overlay(
        original_img_np=artifact_img_np, 
        feature_matrix=feature_matrix, 
        min_area=min_area, 
        alpha=alpha_artifact, 
        color_rgb=(255, 0, 0)
    )
    
    overlay_restored = generate_artifact_overlay(
        original_img_np=restored_img_np, 
        feature_matrix=feature_matrix, 
        min_area=min_area, 
        alpha=alpha_restored, 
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