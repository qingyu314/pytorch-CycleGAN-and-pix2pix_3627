# NR_IQA/option_iqa.py
import argparse

class IQAOptions:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="无参考图像质量评估 (NR-IQA) 配置选项")
        self.initialize()

    def initialize(self):
        self.parser.add_argument('--checkpoints_dir', type=str, required=True, help='模型权重所在的文件夹路径')
        self.parser.add_argument('--test_dir', type=str, required=True, help='待评估测试集图像的文件夹路径')

        self.parser.add_argument('--input_nc', type=int, default=1, help='输入图像通道数')

        # 在 option_iqa.py 适当位置修改/添加以下参数
        self.parser.add_argument('--ref_dir_deg', type=str, default=None, help='低质量极端伪影参考图文件夹路径')
        self.parser.add_argument('--ref_dir_res', type=str, default=None, help='高质量清晰参考图文件夹路径')
        
        # 💡 解耦生成器 A 和 B 的网络架构
        self.parser.add_argument('--model_type_A', type=str, default='resnet_9blocks', help='G_A 架构类型 (如 speckle_physical)')
        self.parser.add_argument('--model_type_B', type=str, default='resnet_9blocks', help='G_B 架构类型 (如 resnet_9blocks)')
        
        self.parser.add_argument('--netD', type=str, default='basic', help='判别器架构类型')
        self.parser.add_argument('--ndf', type=int, default=64, help='判别器基础通道数')
        self.parser.add_argument('--n_layers_D', type=int, default=3, help='判别器层数')
        self.parser.add_argument('--device', type=str, default='cuda:0', help='运行设备: cuda:0 或 cpu')
        
        # 💡 新增特征提取策略开关
        self.parser.add_argument('--eval_mode', type=str, default='rank_weighted', choices=['rank_weighted', 'global_mean'], 
                                 help='特征池化策略: 局部锚定(bottom_k) 或 全局均值(global_mean)')
        
        self.parser.add_argument('--project_name', type=str, default='IQA_Evaluation', help='WandB 项目名称')

    def parse(self):
        opt = self.parser.parse_args()
        print("-------------- 评估参数配置 --------------")
        for k, v in sorted(vars(opt).items()):
            print(f"{k:>15}: {v}")
        print("------------------------------------------")
        return opt