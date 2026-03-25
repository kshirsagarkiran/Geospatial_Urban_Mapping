import os
import torch
import numpy as np
import rasterio
import random
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import median_filter

class SARLandcoverDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, patch_size=256, is_train=True, patches_per_image=15):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.patch_size = patch_size
        self.is_train = is_train
        self.patches_per_image = patches_per_image
        self.images = sorted([f for f in os.listdir(img_dir) if f.endswith('.tif')])
        
        # Mapping 9 Dynamic World classes to our 4 target classes
        self.mapping = np.array([0, 1, 1, 1, 1, 1, 2, 3, 3])

    def __len__(self):
        # Multiply perceived length so we extract multiple patches per image per epoch
        return len(self.images) * self.patches_per_image 

    def __getitem__(self, idx):
        actual_idx = idx % len(self.images)
        img_name = self.images[actual_idx]
        lbl_name = img_name.replace('s1_', 'lc_')
        
        with rasterio.open(os.path.join(self.img_dir, img_name)) as src_img:
            img = src_img.read([1, 2]) # Read VV and VH
        with rasterio.open(os.path.join(self.lbl_dir, lbl_name)) as src_lbl:
            lbl = src_lbl.read(1).astype(int)

        # 1. Normalization
        img = np.nan_to_num(img)
        img = np.clip(img, -35.0, 5.0)
        img = (img + 35.0) / 40.0
        
        # 2. Despeckling
        img[0] = median_filter(img[0], size=3)
        img[1] = median_filter(img[1], size=3)
        
        # 3. SAR-NDI Upgrade (Normalized Ratio)
        vv = img[0]
        vh = img[1]
        ratio = (vv - vh) / (vv + vh + 1e-6)
        ratio = (ratio + 1.0) / 2.0 
        img = np.stack([vv, vh, ratio], axis=0) # Shape: [3, H, W]

        # 4. Label Mapping
        lbl = np.clip(lbl, 0, 8)
        lbl = self.mapping[lbl]

        # 5. Grid Alignment
        min_h = min(img.shape[1], lbl.shape[0])
        min_w = min(img.shape[2], lbl.shape[1])
        img = img[:, :min_h, :min_w]
        lbl = lbl[:min_h, :min_w]

        # 6. Dynamic Random Cropping / Padding
        _, h, w = img.shape
        if h >= self.patch_size and w >= self.patch_size:
            y = random.randint(0, h - self.patch_size)
            x = random.randint(0, w - self.patch_size)
            img = img[:, y:y+self.patch_size, x:x+self.patch_size]
            lbl = lbl[y:y+self.patch_size, x:x+self.patch_size]
        else:
            pad_h, pad_w = max(0, self.patch_size - h), max(0, self.patch_size - w)
            img = np.pad(img, ((0,0), (0, pad_h), (0, pad_w)), mode='reflect')
            lbl = np.pad(lbl, ((0, pad_h), (0, pad_w)), mode='reflect')
            img = img[:, :self.patch_size, :self.patch_size]
            lbl = lbl[:self.patch_size, :self.patch_size]

        # 7. Heavy Augmentation
        if self.is_train:
            if random.random() > 0.5:
                img = np.flip(img, axis=2).copy()
                lbl = np.flip(lbl, axis=1).copy()
            if random.random() > 0.5:
                img = np.flip(img, axis=1).copy()
                lbl = np.flip(lbl, axis=0).copy()
            
            k = random.randint(0, 3)
            img = np.rot90(img, k, axes=(1, 2)).copy()
            lbl = np.rot90(lbl, k, axes=(0, 1)).copy()
            
            # Adversarial Noise Injection (30% chance)
            if random.random() > 0.7:
                noise = np.random.normal(0, 0.02, img.shape) 
                img = img + noise
                img = np.clip(img, 0.0, 1.0) 

        return torch.from_numpy(img).float(), torch.tensor(lbl).long()

def get_dataloader(img_dir, lbl_dir, batch_size=8, is_train=True):
    ds = SARLandcoverDataset(img_dir, lbl_dir, patch_size=256, is_train=is_train)
    return DataLoader(ds, batch_size=batch_size, shuffle=is_train, drop_last=True, num_workers=4, pin_memory=True)