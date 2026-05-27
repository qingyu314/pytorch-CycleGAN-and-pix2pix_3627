import os
from data.base_dataset import BaseDataset, get_transform
from data.image_folder import make_dataset
from PIL import Image
import random
import torchvision.transforms as transforms  # 新增导入 torchvision.transforms


class Ultrasound3Dataset(BaseDataset):
    """
    This dataset class can load unaligned/unpaired datasets for ultrasound images.

    It requires two directories to host training images from domain A '/path/to/data/trainA'
    and from domain B '/path/to/data/trainB' respectively.
    """

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new dataset-specific options, and rewrite default values for existing options."""
        # 超声图像为单通道灰度图，重写输入输出通道的默认值
        parser.set_defaults(input_nc=1, output_nc=1)
        # 核心修改：将预处理模式改为纯 'resize' (默认会缩放至 load_size，即 256)
        # 这样 get_transform 就会跳过所有的 crop 操作，完美满足你的需求
        parser.set_defaults(preprocess='resize', load_size=256)
        return parser

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        self.dir_A = os.path.join(opt.dataroot, opt.phase + 'A')  # create a path '/path/to/data/trainA'
        self.dir_B = os.path.join(opt.dataroot, opt.phase + 'B')  # create a path '/path/to/data/trainB'

        self.A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))   # load images from '/path/to/data/trainA'
        self.B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))    # load images from '/path/to/data/trainB'
        self.A_size = len(self.A_paths)  # get the size of dataset A
        self.B_size = len(self.B_paths)  # get the size of dataset B
        btoA = self.opt.direction == 'BtoA'
        input_nc = self.opt.output_nc if btoA else self.opt.input_nc       # get the number of channels of input image
        output_nc = self.opt.input_nc if btoA else self.opt.output_nc      # get the number of channels of output image
        
        # apply image transformation
        self.transform_A = get_transform(self.opt, grayscale=(input_nc == 1))
        self.transform_B = get_transform(self.opt, grayscale=(output_nc == 1))

        # 核心新增：定义额外的随机几何变换模块
        self.random_aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),  # 50%概率水平翻转 (镜面)
            transforms.RandomVerticalFlip(p=0.5),    # 50%概率垂直翻转
            
            # 核心升级：等概率随机选取四个基准方向之一，并在这个方向上做 ±15° 的小范围偏移
            transforms.RandomChoice([
                transforms.RandomRotation(degrees=(-15, 15)),   # 0° 附近 (-15° ~ 15°)
                transforms.RandomRotation(degrees=(75, 105)),   # 90° 附近 (75° ~ 105°)
                transforms.RandomRotation(degrees=(165, 195)),  # 180° 附近 (165° ~ 195°)
                transforms.RandomRotation(degrees=(255, 285))   # 270° 附近 (255° ~ 285°)
            ])
        ])

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index (int)      -- a random integer for data indexing

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor)       -- an image in the input domain
            B (tensor)       -- its corresponding image in the target domain
            A_paths (str)    -- image paths
            B_paths (str)    -- image paths
        """
        A_path = self.A_paths[index % self.A_size]  # make sure index is within then range
        if self.opt.serial_batches:   # make sure index is within then range
            index_B = index % self.B_size
        else:   # randomize the index for domain B to avoid fixed pairs.
            index_B = random.randint(0, self.B_size - 1)
        B_path = self.B_paths[index_B]
        
        A_img = Image.open(A_path).convert('RGB')
        B_img = Image.open(B_path).convert('RGB')
        
        # 核心新增：在原有基础变换之前，先对读取出的 PIL Image 施加随机翻转和旋转
        A_img = self.random_aug(A_img)
        B_img = self.random_aug(B_img)
        
        # apply image transformation (resize, ToTensor, Normalize)
        A = self.transform_A(A_img)
        B = self.transform_B(B_img)

        return {'A': A, 'B': B, 'A_paths': A_path, 'B_paths': B_path}

    def __len__(self):
        """Return the total number of images in the dataset.

        As we have two datasets with potentially different number of images,
        we take a maximum of
        """
        return max(self.A_size, self.B_size)