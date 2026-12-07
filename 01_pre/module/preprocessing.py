"""이미지 전처리, 데이터 증강, DataLoader 생성."""
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .data_load import FitnessDataset
from .modeling import RANDOM_SEED

# 데이터 증강 수치 고정
FLIP_P = 0.5 # 좌우 반전
BRIGHTNESS = 0.3 # 밝기 조절


# preprocess: 전처리 방법 (resize / padding / resize_padding)
# augment: 증강 방법 (none / flip / brightness / flip_brightness)
# train: 학습 데이터 여부 (True / False)
def make_transform(preprocess, augment, train):
    # 원본 이미지: 384 x 216 (가로 x 세로)
    if preprocess == "resize":
        steps = [transforms.Resize((224, 224))]
    elif preprocess == "padding":
        steps = [transforms.Pad((0, 84, 0, 84), fill=0)]
    elif preprocess == "resize_padding":
        steps = [
            transforms.Resize((126, 224)),
            transforms.Pad((0, 49, 0, 49), fill=0)
        ]
    else:
        raise ValueError("잘못된 전처리 이름: " + preprocess)

    if augment not in ["none", "flip", "brightness", "flip_brightness"]:
        raise ValueError("잘못된 증강 이름: " + augment)

    # 데이터 증강은 Train에만 적용
    if train:
        if augment in ["flip", "flip_brightness"]:
            steps.append(transforms.RandomHorizontalFlip(p=FLIP_P))
        if augment in ["brightness", "flip_brightness"]:
            steps.append(transforms.ColorJitter(brightness=BRIGHTNESS))

    # 모든 이미지에 공통 적용 (ImageNet 기준)
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ))
    return transforms.Compose(steps)


# batch_size: 한 번에 처리할 이미지 수
def make_loaders(preprocess, augment, batch_size):
    train_transform = make_transform(preprocess, augment, True)
    eval_transform = make_transform(preprocess, "none", False)

    train_dataset = FitnessDataset("train", train_transform)
    val_dataset = FitnessDataset("val", eval_transform)
    test_dataset = FitnessDataset("test", eval_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, train_dataset.class_names
