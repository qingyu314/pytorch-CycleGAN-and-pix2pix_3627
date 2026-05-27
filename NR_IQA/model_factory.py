# NR_IQA/model_factory.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
from models import networks

class ModelFactory:
    @classmethod
    def create_G_model(cls, model_type: str, weight_path: str, device: str, input_nc: int):
        """动态构建生成器模型"""
        if model_type == "resnet_9blocks":
            net = networks.define_G(
                input_nc=input_nc, output_nc=input_nc, ngf=64, netG='resnet_9blocks',
                norm='instance', use_dropout=False, init_type='normal', init_gain=0.02
            )
        elif model_type == "speckle_physical":
            # 💡 实例化物理散斑模型
            net = networks.SpecklePhysicalGenerator(kernel_size=31)
        else:
            raise ValueError(f"未知的生成器类型: {model_type}")

        return cls._load_weights(net, weight_path, device)

    @classmethod
    def create_D_model(cls, netD_type: str, weight_path: str, device: str, input_nc: int, ndf: int, n_layers_D: int):
        net = networks.define_D(
            input_nc=input_nc, ndf=ndf, netD=netD_type, n_layers_D=n_layers_D,
            norm='instance', init_type='normal', init_gain=0.02
        )
        return cls._load_weights(net, weight_path, device)

    @staticmethod
    def _load_weights(net, path, device):
        if not os.path.exists(path):
            print(f"⚠️ [警告] 未找到权重文件: {path}，将返回随机初始化的模型。")
            return net
            
        device_obj = torch.device(device)
        state_dict = torch.load(path, map_location=device_obj, weights_only=True)
        if hasattr(state_dict, '_metadata'):
            del state_dict._metadata
        clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        for k in list(clean_state_dict.keys()):
            if 'num_batches_tracked' in k:
                del clean_state_dict[k]
        net.load_state_dict(clean_state_dict, strict=False)
        return net