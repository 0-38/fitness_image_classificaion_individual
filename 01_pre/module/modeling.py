"""ResNet18 모델 생성, 학습 및 검증. 파일 저장은 하지 않음."""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models
from sklearn.metrics import f1_score

# 모든 실험에서 동일하게 사용하는 고정값
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


0# 모든 실험에서 동일한 랜덤 시드 사용
def set_seed():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# num_classes: 운동 종류 개수
# mode: feature_extraction / partial_fine_tuning / full_fine_tuning / scratch
# 기존 fine_tuning 이름도 Full Fine-tuning으로 사용 가능
def make_model(num_classes, mode, trainable_layers=None):
    if mode not in ["feature_extraction", "partial_fine_tuning",
                    "full_fine_tuning", "fine_tuning", "scratch"]:
        raise ValueError("잘못된 학습 방식: " + mode)

    # Partial의 학습 범위는 실행 파일에서 직접 지정
    if mode == "partial_fine_tuning" and trainable_layers is None:
        raise ValueError("Partial에서는 trainable_layers를 직접 지정하세요.")
    if mode == "partial_fine_tuning" and not isinstance(trainable_layers, (list, tuple)):
        raise TypeError("trainable_layers는 레이어 이름의 리스트 또는 튜플이어야 합니다.")

    # Scratch는 사전 학습 없이 초기화, 나머지는 ImageNet 가중치 사용
    if mode == "scratch":
        model = models.resnet18(weights=None)
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if mode == "feature_extraction":
        # 전체 Backbone 동결
        for param in model.parameters():
            param.requires_grad = False

    elif mode == "partial_fine_tuning":
        # 전체 Backbone 동결
        for param in model.parameters():
            param.requires_grad = False

        # 사용자가 선택한 레이어만 학습 허용
        for layer_name in trainable_layers:
            if not isinstance(layer_name, str) or not layer_name or layer_name.split(".")[0] == "fc":
                raise ValueError("Backbone 레이어 이름만 지정하세요. FC는 자동으로 학습됩니다.")
            try:
                layer = model.get_submodule(layer_name)
            except AttributeError as error:
                raise ValueError(f"존재하지 않는 레이어: {layer_name}") from error
            params = list(layer.parameters())
            if not params:
                raise ValueError(f"학습 가능한 파라미터가 없는 레이어: {layer_name}")
            for param in params:
                param.requires_grad = True

    else:
        # Full Fine-tuning / Scratch: 전체 가중치 학습
        for param in model.parameters():
            param.requires_grad = True

    # 새로운 FC Layer는 모든 방식에서 학습 가능
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    if training:
        model.train()

        # 동결된 BatchNorm의 running statistics도 고정
        # Partial에서는 학습하도록 선택된 BatchNorm만 학습 모드 유지
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                if not layer.weight.requires_grad:
                    layer.eval()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    y_true = []
    y_pred = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()

        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()

        # Train과 Validation 모두 Epoch 전체의 정답과 예측 수집
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    count = len(loader.dataset)
    return total_loss / count, correct / count, y_true, y_pred


# criterion: 직접 생성한 손실 함수
# optimizer: 직접 생성한 Optimizer (학습률 등 포함)
# epochs: 직접 지정하는 학습 반복 횟수
def train_model(model, train_loader, val_loader, criterion, optimizer,
                epochs):
    if epochs < 1:
        raise ValueError("epochs는 1 이상이어야 합니다.")

    history = []
    best_val_f1_score = -1.0
    val_accuracy_at_best_f1 = 0.0
    class_ids = list(range(model.fc.out_features))
    best_epoch = 0
    best_weights = None

    # GPU 연산 완료 시점에 맞춰 시간 측정
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_true, train_pred = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_acc, val_true, val_pred = run_epoch(
            model, val_loader, criterion
        )
        # 배치별 F1 평균이 아닌 Epoch 전체 Macro F1-score
        train_f1 = f1_score(train_true, train_pred, labels=class_ids,
                            average="macro", zero_division=0)
        val_f1 = f1_score(val_true, val_pred, labels=class_ids,
                          average="macro", zero_division=0)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "train_f1_score": train_f1,
            "val_f1_score": val_f1
        })

        # 검증 Macro F1-score가 가장 높은 모델의 가중치 기억
        if val_f1 > best_val_f1_score:
            best_val_f1_score = val_f1
            val_accuracy_at_best_f1 = val_acc
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:02d}/{epochs} | "
              f"Train Loss: {train_loss:.4f}, F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f}, F1: {val_f1:.4f}", flush=True)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - start

    # 전체 Epoch 중 가장 좋은 검증 모델로 복원
    model.load_state_dict(best_weights)
    info = {
        "best_epoch": best_epoch,
        "best_val_f1_score": best_val_f1_score,
        "val_accuracy_at_best_f1": val_accuracy_at_best_f1,
        "train_time_sec": train_time
    }
    return model, pd.DataFrame(history), info
