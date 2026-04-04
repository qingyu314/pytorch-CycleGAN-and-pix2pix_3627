# NR_IQA/options_iqa.py
import argparse

class IQAOptions:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="无参考图像质量评估 (NR-IQA) 配置选项")
        self.initialize()

    def initialize(self):
        # 核心路径参数 (优化：只传文件夹)
        self.parser.add_argument('--checkpoints_dir', type=str, required=True, 
                                 help='模型权重所在的文件夹路径 (例如: ./checkpoints/face_img)')
        self.parser.add_argument('--test_dir', type=str, required=True, 
                                 help='待评估测试集图像的文件夹路径')

        # 图像域参数
        self.parser.add_argument('--input_nc', type=int, default=1, 
                                 help='输入图像通道数: 1为超声/灰度图, 3为自然/RGB图像')
        
        # 模型与硬件参数
        self.parser.add_argument('--model_type', type=str, default='resnet_9blocks', help='生成器架构类型')
        self.parser.add_argument('--device', type=str, default='cuda:0', help='运行设备: cuda:0 或 cpu')
        
        # WandB 实验记录参数
        self.parser.add_argument('--project_name', type=str, default='IQA_Evaluation', help='WandB 项目名称')

        self.parser.add_argument('-p', '--physical', type=str, default='n', choices=['y', 'n'],
                                 help='是否为物理退化版本。传 y 则仅使用 G_B 进行单臂打分。')

    def parse(self):
        opt = self.parser.parse_args()
        print("-------------- 评估参数配置 --------------")
        for k, v in sorted(vars(opt).items()):
            print(f"{k:>15}: {v}")
        print("------------------------------------------")
        return opt