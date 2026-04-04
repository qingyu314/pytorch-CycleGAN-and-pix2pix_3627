import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from scipy import linalg
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

class BaseMetric:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
    def evaluate(self, hq_dir, fake_dir, match_suffix=""):
        raise NotImplementedError

class PairedMetric(BaseMetric):
    def _get_paired_images(self, hq_dir, fake_dir, match_suffix):
        fake_paths = [f for f in os.listdir(fake_dir) if f.lower().endswith(('.png', '.jpg'))]
        paired_data = []
        for fake_name in fake_paths:
            # 核心匹配逻辑：把后缀抹掉去找原图
            hq_name = fake_name.replace(match_suffix, "") if match_suffix else fake_name
            hq_path, fake_path = os.path.join(hq_dir, hq_name), os.path.join(fake_dir, fake_name)
            
            if os.path.exists(hq_path):
                img_fake = cv2.imread(fake_path, cv2.IMREAD_GRAYSCALE)
                img_hq = cv2.imread(hq_path, cv2.IMREAD_GRAYSCALE)
                # 尺寸对齐保护
                if img_fake.shape != img_hq.shape:
                    img_fake = cv2.resize(img_fake, (img_hq.shape[1], img_hq.shape[0]))
                paired_data.append((img_hq, img_fake))
        return paired_data

class PSNRMetric(PairedMetric):
    def evaluate(self, hq_dir, fake_dir, match_suffix=""):
        data = self._get_paired_images(hq_dir, fake_dir, match_suffix)
        return sum(psnr(hq, fake, data_range=255) for hq, fake in data) / len(data) if data else 0.0

class SSIMMetric(PairedMetric):
    def evaluate(self, hq_dir, fake_dir, match_suffix=""):
        data = self._get_paired_images(hq_dir, fake_dir, match_suffix)
        return sum(ssim(hq, fake, data_range=255) for hq, fake in data) / len(data) if data else 0.0

class ImageFolderDataset(Dataset):
    def __init__(self, folder_path):
        self.paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg'))]
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx): return self.transform(Image.open(self.paths[idx]).convert('RGB'))

class InceptionV3FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        inception = models.inception_v3(pretrained=True, transform_input=False)
        self.blocks = nn.Sequential(
            inception.Conv2d_1a_3x3, inception.Conv2d_2a_3x3, inception.Conv2d_2b_3x3,
            nn.MaxPool2d(3, stride=2), inception.Conv2d_3b_1x1, inception.Conv2d_4a_3x3,
            nn.MaxPool2d(3, stride=2), inception.Mixed_5b, inception.Mixed_5c,
            inception.Mixed_5d, inception.Mixed_6a, inception.Mixed_6b, inception.Mixed_6c,
            inception.Mixed_6d, inception.Mixed_6e, inception.Mixed_7a, inception.Mixed_7b,
            inception.Mixed_7c, nn.AdaptiveAvgPool2d((1, 1))
        )
        self.eval()
    def forward(self, x): return self.blocks(x).view(x.size(0), -1)

class FIDMetric(BaseMetric):
    def __init__(self, device='cuda'):
        super().__init__(device)
        self.model = InceptionV3FeatureExtractor().to(self.device)

    @torch.no_grad()
    def _get_features(self, dataloader):
        features = []
        for batch in tqdm(dataloader, desc="提取 FID 特征"):
            features.append(self.model(batch.to(self.device)).cpu().numpy())
        return np.concatenate(features, axis=0)

    def evaluate(self, hq_dir, fake_dir, match_suffix=""):
        real_loader = DataLoader(ImageFolderDataset(hq_dir), batch_size=32, num_workers=4)
        fake_loader = DataLoader(ImageFolderDataset(fake_dir), batch_size=32, num_workers=4)
        
        mu1, sigma1 = np.mean((f1 := self._get_features(real_loader)), axis=0), np.cov(f1, rowvar=False)
        mu2, sigma2 = np.mean((f2 := self._get_features(fake_loader)), axis=0), np.cov(f2, rowvar=False)
        
        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if np.iscomplexobj(covmean): covmean = covmean.real
        return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)

class MetricFactory:
    _registry = {'psnr': PSNRMetric, 'ssim': SSIMMetric, 'fid': FIDMetric}
    @classmethod
    def get_metric(cls, metric_name, device='cuda'):
        return cls._registry[metric_name.lower()](device=device)