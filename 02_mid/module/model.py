"""12개 운동 분류용 ImageNet ResNet18 및 선택적 Dropout."""
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


def build_model(num_classes=12, pretrained=True, dropout=0.0):
    if not 0 <= dropout < 1:
        raise ValueError('dropout은 0 이상 1 미만이어야 합니다.')
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    # dropout=0이면 기존 모델 구조/체크포인트와 호환.
    if dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model
