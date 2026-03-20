# NR_IQA/model_factory.py
import torch
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
from models import networks

class ModelFactory:
    @classmethod
    def create_model(cls, model_type: str, weight_path: str, device: str, input_nc: int):
        """根据传入的 input_nc 动态构建对应通道数的模型"""
        
        if model_type == "resnet_9blocks":
            net = networks.define_G(
                input_nc=input_nc, output_nc=input_nc, ngf=64, netG='resnet_9blocks',
                norm='instance', use_dropout=False, init_type='normal', init_gain=0.02
            )
        else:
            raise ValueError(f"未知的模型类型: {model_type}")

        net = cls._load_weights(net, weight_path, device)
        return net

    @staticmethod
    def _load_weights(net, path, device):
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