"""
Oxford-IIIT Pet Dataset for binary segmentation.

Dataset details:
    - 7,349 images of cats and dogs
    - Pixel-level segmentation masks with 3 original classes:
        1 = foreground (pet body)
        2 = background
        3 = border/boundary
    - We convert to binary: 1 = pet, 0 = everything else

Augmentation strategy:
    - Spatial transforms (flip, rotate) applied identically to image AND mask
    - Color transforms (jitter) applied to image ONLY
    - NEAREST interpolation for mask resizing (preserves label integrity)

Reference:
    Parkhi et al., "Cats and Dogs", CVPR 2012.
"""

import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from config import Config


# CIFAR-10 had class names; here are the segmentation classes
CLASSES = ("background", "pet")


class PetSegmentationDataset(Dataset):
    """
    Oxford-IIIT Pet binary segmentation dataset.

    Loads images and segmentation masks, resizes to a fixed size,
    converts masks to binary (pet vs background), and applies
    synchronized augmentations.

    Args:
        root:      Data download directory.
        split:     'trainval' or 'test'.
        img_size:  Square resize dimension.
        augment:   Whether to apply training augmentations.
    """

    def __init__(self, root=None, split="trainval", img_size=None, augment=False):
        self.img_size = img_size or Config.img_size
        self.augment = augment

        self.dataset = torchvision.datasets.OxfordIIITPet(
            root=root or Config.data_root,
            split=split,
            target_types="segmentation",
            download=True,
        )

        self.normalize = transforms.Normalize(
            mean=Config.image_mean,
            std=Config.image_std,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, mask = self.dataset[idx]

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(np.array(mask))

        # Resize (bilinear for image, nearest for mask to preserve labels)
        image = TF.resize(
            image,
            [self.img_size, self.img_size],
            interpolation=transforms.InterpolationMode.BILINEAR,
        )
        mask = TF.resize(
            mask,
            [self.img_size, self.img_size],
            interpolation=transforms.InterpolationMode.NEAREST,
        )

        # Synchronized augmentations
        if self.augment:
            image, mask = self._augment(image, mask)

        # Convert to tensors
        image = self.normalize(TF.to_tensor(image))
        mask = torch.from_numpy(np.array(mask)).long()

        # Binary mask: 1 = pet (class 1 in original), 0 = everything else
        mask = (mask == 1).float()

        return image, mask

    def _augment(self, image, mask):
        """
        Apply synchronized spatial augmentations to image and mask.

        Spatial transforms use identical random parameters for both.
        Color transforms apply to the image only.
        """
        # Horizontal flip (p=0.5)
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # Vertical flip (p=0.3)
        if random.random() > 0.7:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        # Random rotation ±15°
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image = TF.rotate(
                image, angle, interpolation=transforms.InterpolationMode.BILINEAR
            )
            mask = TF.rotate(
                mask, angle, interpolation=transforms.InterpolationMode.NEAREST
            )

        # Color jitter (image only)
        if random.random() > 0.5:
            image = transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
            )(image)

        return image, mask


def get_dataloaders(batch_size=None, img_size=None):
    """
    Create training and test DataLoaders.

    Args:
        batch_size: Override config batch size.
        img_size:   Override config image size.

    Returns:
        Tuple of (train_loader, test_loader).
    """
    bs = batch_size or Config.batch_size
    size = img_size or Config.img_size

    trainset = PetSegmentationDataset(split="trainval", img_size=size, augment=True)
    testset = PetSegmentationDataset(split="test", img_size=size, augment=False)

    trainloader = DataLoader(
        trainset,
        batch_size=bs,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=Config.pin_memory,
    )
    testloader = DataLoader(
        testset,
        batch_size=bs,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=Config.pin_memory,
    )

    return trainloader, testloader


if __name__ == "__main__":
    trainloader, testloader = get_dataloaders()
    print(f"Train: {len(trainloader.dataset)} samples, {len(trainloader)} batches")
    print(f"Test:  {len(testloader.dataset)} samples, {len(testloader)} batches")

    images, masks = next(iter(trainloader))
    print(f"Image batch: {images.shape}, dtype={images.dtype}")
    print(f"Mask batch:  {masks.shape}, dtype={masks.dtype}")
    print(f"Mask unique values: {masks.unique().tolist()}")
