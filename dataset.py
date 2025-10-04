# dataset.py
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np

class BrainMRIDataset(Dataset):
    """Custom Dataset for loading Brain MRI images and their masks from nested folders."""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # --- NEW LOGIC: Walk through subdirectories to find image-mask pairs ---
        self.image_paths = []
        self.mask_paths = []
        
        # os.walk is perfect for traversing nested directories
        for dirpath, _, filenames in os.walk(root_dir):
            for filename in filenames:
                # We are looking for the image file
                if filename.endswith('.tif') and '_mask' not in filename:
                    img_path = os.path.join(dirpath, filename)
                    mask_path = img_path.replace('.tif', '_mask.tif')
                    
                    # Ensure the corresponding mask file exists
                    if os.path.exists(mask_path):
                        self.image_paths.append(img_path)
                        self.mask_paths.append(mask_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        mask_path = self.mask_paths[index]
        
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        
        # We only normalize the mask values, not its dimensions
        mask[mask == 255.0] = 1.0
        
        return image, mask