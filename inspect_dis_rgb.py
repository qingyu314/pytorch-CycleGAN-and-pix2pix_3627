import os
import torch
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

try:
    from models import networks
except ImportError:
    print("错误：请确保在 pytorch-CycleGAN-and-pix2pix 根目录下运行此脚本。")
    exit()

def get_next_index(folder, filename_base):
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        return 0
    
    existing_files = [f for f in os.listdir(folder) if f.endswith(('.npy', '.png'))]
    indices = [0]
    for f in existing_files:
        parts = f.split('_')
        if len(parts) > 1 and parts[0].isdigit():
            base_part = "_".join(parts[1:]).split('.')[0]
            if base_part.startswith(filename_base):
                indices.append(int(parts[0]))
    return max(indices) + 1

def save_data(data, save_dir, base_name, idx, label):
    raw_folder = os.path.join(save_dir, "values")
    viz_folder = os.path.join(save_dir, "visuals")
    os.makedirs(raw_folder, exist_ok=True)
    os.makedirs(viz_folder, exist_ok=True)

    filename = f"{idx}_{base_name}_{label}"
    
    np.save(os.path.join(raw_folder, f"{filename}.npy"), data)
    
    plt.figure(figsize=(6, 5))
    # 使用 RdBu_r 色图：红色代表偏向 True(真)，蓝色代表偏向 False(假)
    plt.imshow(data, cmap='RdBu_r', vmin=-1, vmax=1) 
    plt.colorbar()
    plt.title(f"Score Map: {label} (Avg: {data.mean():.4f})")
    plt.savefig(os.path.join(viz_folder, f"{filename}.png"))
    plt.close()

def load_discriminator(path, device, input_nc):
    state_dict = torch.load(path, map_location=device, weights_only=False)
    
    netD = networks.define_D(
        input_nc=input_nc, 
        ndf=64, 
        netD='basic', 
        n_layers_D=3, 
        norm='instance', 
        init_type='normal', 
        init_gain=0.02
    )
    
    netD.to(device)
    
    if 'module.' in list(state_dict.keys())[0]:
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v
        netD.load_state_dict(new_state_dict)
    else:
        netD.load_state_dict(state_dict)
    
    netD.eval()
    return netD

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints_dir', '-c', type=str, required=True, help='D_A D_B所在目录')
    parser.add_argument('--input', '-i', type=str, required=True, help='输入图片路径')
    
    # 针对自然图像，将默认通道数改为 3
    parser.add_argument('--input_nc', type=int, default=3, help='# of input image channels: 3 for RGB')
    parser.add_argument('--output_nc', type=int, default=3, help='# of output image channels: 3 for RGB')
    parser.add_argument('--load_size', type=int, default=256, help='scale images to this size')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"正在加载判别器 (input_nc={args.input_nc})...")
    netD_A = load_discriminator(os.path.join(args.checkpoints_dir, 'latest_net_D_A.pth'), device, args.input_nc)
    netD_B = load_discriminator(os.path.join(args.checkpoints_dir, 'latest_net_D_B.pth'), device, args.input_nc)

    img_path = args.input
    img_name = os.path.basename(img_path).split('.')[0]
    
    # ================= 标准自然图像的预处理 =================
    transform_list = []
    
    # 如果明确指定了单通道，则加上 Grayscale；否则保持 RGB
    if args.input_nc == 1:
        transform_list.append(transforms.Grayscale(1))
        
    # 测试/推理阶段通常使用 Resize 到固定尺寸（双三次插值）
    transform_list.append(transforms.Resize((args.load_size, args.load_size), transforms.InterpolationMode.BICUBIC))
    
    # 转为张量
    transform_list.append(transforms.ToTensor())
    
    # 归一化操作 (-1 到 1)
    if args.input_nc == 1:
        transform_list.append(transforms.Normalize((0.5,), (0.5,)))
    else:
        transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))

    transform = transforms.Compose(transform_list)
    
    # 自然图像标准读取：以 RGB 格式读取
    raw_image = Image.open(img_path).convert('RGB')
    img_tensor = transform(raw_image).unsqueeze(0).to(device)
    # =========================================================

    with torch.no_grad():
        out_a = netD_A(img_tensor).cpu().numpy().squeeze()
        out_b = netD_B(img_tensor).cpu().numpy().squeeze()

    save_base_dir = "./raw_data/datafolder"
    idx = get_next_index(os.path.join(save_base_dir, "values"), img_name)

    save_data(out_a, save_base_dir, img_name, idx, "D_A")
    save_data(out_b, save_base_dir, img_name, idx, "D_B")

    print(f"处理完成！")
    print(f"输入形状: {img_tensor.shape}")
    print(f"序号: {idx}")
    print(f"原始数值保存在: {save_base_dir}/values/")
    print(f"可视化保存在: {save_base_dir}/visuals/")

if __name__ == '__main__':
    main()