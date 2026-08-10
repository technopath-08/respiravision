import os
import cv2
import torch
import pandas as pd

from torch.utils.data import Dataset
from torchvision import transforms


class CheXMaskDataset(Dataset):

    def __init__(self, image_dir, mask_dir, img_size=256):

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.img_size = img_size

        self.image_files = sorted(
            os.listdir(image_dir)
        )

        self.transform_image = transforms.Compose([

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.transform_mask = transforms.Compose([
            transforms.ToTensor()
        ])

    def __len__(self):

        return len(self.image_files)

    def __getitem__(self, idx):

        image_name = self.image_files[idx]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        mask_path = os.path.join(
            self.mask_dir,
            image_name
        )

        # ==========================================
        # LOAD IMAGE
        # ==========================================

        image = cv2.imread(image_path)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (self.img_size, self.img_size)
        )

        # ==========================================
        # LOAD MASK
        # ==========================================

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        mask = cv2.resize(
            mask,
            (self.img_size, self.img_size),
            interpolation=cv2.INTER_NEAREST
        )

        # ==========================================
        # NORMALIZE MASK
        # ==========================================

        mask = mask / 255.0

        # ==========================================
        # TRANSFORMS
        # ==========================================

        image = self.transform_image(image)

        mask = self.transform_mask(mask)

        mask = (mask > 0.5).float()

        return image, mask