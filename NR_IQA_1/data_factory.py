# NR_IQA/data_factory.py
import torchvision.transforms as transforms
from PIL import Image
import torch

def center_crop_square(img):
    """
    辅助函数：以最短边为边长，从图像绝对中心裁剪出一个最大的正方形
    这保证了 IQA 打分时的图像视野与 CycleGAN 训练时完全一致
    """
    width, height = img.size
    short_edge = min(width, height)
    
    # 计算居中裁剪的四个边界坐标
    left = (width - short_edge) // 2
    top = (height - short_edge) // 2
    right = left + short_edge
    bottom = top + short_edge
    
    return img.crop((left, top, right, bottom))


class DataPreprocessorFactory:
    
    @staticmethod
    def get_preprocessor(input_nc: int):
        """
        根据通道数自动生成预处理 pipeline。
        nc=1 (超声): 强制转灰度
        nc=3 (自然图像): 保持 RGB
        """
        transform_list = []
        
        # 通道处理
        if input_nc == 1:
            transform_list.append(transforms.Grayscale(num_output_channels=1))
            
        # 尺寸与张量转换 (此时传进来的已经是正方形，resize 会等比例平滑缩放至 256x256)
        transform_list.append(transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC))
        transform_list.append(transforms.ToTensor())
        
        # 归一化处理到 [-1, 1]
        if input_nc == 1:
            transform_list.append(transforms.Normalize((0.5,), (0.5,)))
        else:
            transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
            
        return transforms.Compose(transform_list)

    @staticmethod
    def load_and_process(image_path: str, transform) -> torch.Tensor:
        # 读取图像
        img_pil = Image.open(image_path).convert('RGB')
        
        # === 核心修改区：在送入 transform 前进行中心正方形裁剪 ===
        img_pil = center_crop_square(img_pil)
        # ==========================================================
        
        # 执行统一的预处理流水线
        img_tensor = transform(img_pil).unsqueeze(0)
        
        return img_tensor