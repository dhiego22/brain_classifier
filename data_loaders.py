import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import numpy as np
import nibabel as nib
import os

class PairedMRIDataset(Dataset):
    def __init__(self, dir, labels, files,
                 target_shape=(160, 192, 160), margin=5):
        self.dir = dir
        self.labels = labels
        self.files = files
        self.target_shape = target_shape
        self.margin = margin

    def __len__(self):
        return len(self.files)

    def normalize(self, img):
        img = np.nan_to_num(img)
    
        mean = np.mean(img)
        std = np.std(img)
    
        if std > 0:
            img = (img - mean) / std
        else:
            img = np.zeros_like(img)
    
        return img.astype(np.float32)


    def get_crop_box(self, img):
        coords = np.where(img > 0)

        if len(coords[0]) == 0:
            return (
                0, img.shape[0],
                0, img.shape[1],
                0, img.shape[2]
            )

        x0, y0, z0 = np.min(coords, axis=1)
        x1, y1, z1 = np.max(coords, axis=1)

        x0 = max(0, x0 - self.margin)
        y0 = max(0, y0 - self.margin)
        z0 = max(0, z0 - self.margin)

        x1 = min(img.shape[0], x1 + self.margin)
        y1 = min(img.shape[1], y1 + self.margin)
        z1 = min(img.shape[2], z1 + self.margin)

        return x0, x1, y0, y1, z0, z1

    def crop_with_box(self, img, box):
        x0, x1, y0, y1, z0, z1 = box
        return img[x0:x1, y0:y1, z0:z1]

    def pad_or_crop_to_shape(self, img):
        target = self.target_shape

        # Pad if needed
        pads = []
        for current, desired in zip(img.shape, target):
            diff = max(desired - current, 0)
            before = diff // 2
            after = diff - before
            pads.append((before, after))

        img = np.pad(img, pads, mode="constant")

        # Center crop if too large
        slices = []
        for current, desired in zip(img.shape, target):
            if current > desired:
                start = (current - desired) // 2
                end = start + desired
                slices.append(slice(start, end))
            else:
                slices.append(slice(0, current))

        img = img[tuple(slices)]

        return img

    def __getitem__(self, idx):
        file= self.files[idx]

        img = nib.load(
            os.path.join(self.dir, file)
        ).get_fdata()


        mask = (img != 0).astype(np.float32)

        # Normalize first
        img = self.normalize(img)

        # Compute ONE crop box from 3T
        box = self.get_crop_box(img)

        # Apply SAME crop to both modalities
        img = self.crop_with_box(img, box)
        mask = self.crop_with_box(mask, box)

        # Fixed shape for batching
        img = self.pad_or_crop_to_shape(img)
        mask = self.pad_or_crop_to_shape(mask)

        # Add channel dimension
        img = np.expand_dims(img, axis=0)
        mask = np.expand_dims(mask, axis=0)

        label = self.labels[file]

        return (
            torch.tensor(img, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            file,
        )


class NiiDataset(Dataset):
    def __init__(self, data_dir, labels, files):
        self.data_dir = data_dir
        self.labels = labels
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]
        img = nib.load(os.path.join(self.data_dir, file)).get_fdata()
        img = np.expand_dims(img, axis=0)  # Add channel dimension
        label = self.labels[file]
        return torch.tensor(img, dtype=torch.float32), torch.tensor(label, dtype=torch.long), file   
