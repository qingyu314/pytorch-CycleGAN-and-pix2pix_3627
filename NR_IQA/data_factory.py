# NR_IQA/data_factory.py
import torchvision.transforms as transforms
from PIL import Image
import torch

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
            
        # 尺寸与张量转换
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
        img_pil = Image.open(image_path).convert('RGB')
        img_tensor = transform(img_pil).unsqueeze(0)
        return img_tensor