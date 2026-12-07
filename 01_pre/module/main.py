"""실험 설정, 실행, 결과 저장. 저장 경로는 이 파일에서만 지정."""
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from .preprocessing import make_loaders, FLIP_P, BRIGHTNESS
from .modeling import set_seed, make_model, train_model, RANDOM_SEED, DEVICE
from .evaluation import (
    evaluate, plot_confusion_matrix, plot_learning_curve,
    plot_comparison, plot_curve_comparison
)

# 1. 실험 조건: 아래는 작성 예시입니다. 직접 주석을 해제하고 값을 지정하세요.
# mode = "feature_extraction"  # 또는 "partial_fine_tuning", "full_fine_tuning", "scratch"
# trainable_layers = ["layer4"]  # Partial일 때 직접 지정 (FC는 자동 학습)
# batch_size = 32             # 한 배치의 이미지 수
# epochs = 10                 # 학습 반복 횟수
# learning_rate = 0.001      # 학습률
# optimizer_class = torch.optim.Adam  # Optimizer 종류
# optimizer_kwargs = {}      # 추가 옵션. 예: SGD일 때 {"momentum": 0.9}
# criterion = nn.CrossEntropyLoss()    # 손실 함수
# save_dir = Path(__file__).resolve().parent.parent / "results" / "macro_f1" / "feature_extraction"  # 직접 정하는 저장 위치
# preprocess_list = ["resize", "padding", "resize_padding"]
# augment_list = ["none", "flip", "brightness", "flip_brightness"]


def main():
    save_dir.mkdir(parents=True, exist_ok=True)
    criterion.to(DEVICE)
    results = []
    histories = {}

    # 2. 전체 조합 실행
    for preprocess, augment in product(preprocess_list, augment_list):
        set_seed()
        name = preprocess + "_" + augment
        print(f"\n{mode} | {name} | {DEVICE}", flush=True)

        # 실험별 저장 경로
        folder = save_dir / name
        folder.mkdir(parents=True, exist_ok=True)

        # 3. 데이터 전처리
        train_loader, val_loader, test_loader, class_names = make_loaders(
            preprocess, augment, batch_size
        )

        # 4. 모델 생성 및 학습
        model = make_model(
            len(class_names), mode,
            trainable_layers=trainable_layers if mode == "partial_fine_tuning" else None
        )
        # 매 실험마다 새로운 Optimizer 생성 (직접 선택한 종류와 옵션 적용)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optimizer_class(
            trainable_params, lr=learning_rate, **optimizer_kwargs
        )
        model, history, info = train_model(
            model, train_loader, val_loader, criterion, optimizer, epochs
        )

        # 5. 최적 검증 모델로 Test 평가
        scores, report, matrix = evaluate(
            model, test_loader, criterion, class_names
        )
        print(report.round(4))
        print(f"Test Macro F1-score: {scores['f1_score']:.4f}")

        # 6. 결과 저장 (공통 함수에는 저장 경로 없음)
        torch.save(model.state_dict(), folder / "best_model.pth")
        history.to_csv(folder / "history.csv", index=False)
        report.to_csv(folder / "classification_report.csv", encoding="utf-8-sig")
        matrix.to_csv(folder / "confusion_matrix.csv", encoding="utf-8-sig")
        pd.DataFrame({"target_id": range(len(class_names)), "exercise": class_names}).to_csv(
            folder / "class_names.csv", index=False, encoding="utf-8-sig"
        )

        fig = plot_confusion_matrix(matrix)
        fig.savefig(folder / "confusion_matrix.png", dpi=150)
        plt.close(fig)

        for metric in ["loss", "f1_score"]:
            fig = plot_learning_curve(history, metric)
            fig.savefig(folder / (metric + "_curve.png"), dpi=150)
            plt.close(fig)

        # 7. 실험 결과 누적
        result = {
            "experiment": name, "mode": mode,
            "initial_weights": "random" if mode == "scratch" else "ImageNet",
            "trainable_layers": (", ".join([*trainable_layers, "fc"])
                                 if mode == "partial_fine_tuning"
                                 else "fc" if mode == "feature_extraction" else "all"),
            "preprocess": preprocess, "augmentation": augment,
            "batch_size": batch_size, "epochs": epochs,
            "learning_rate": learning_rate, "optimizer": optimizer_class.__name__,
            "optimizer_options": str(optimizer_kwargs),
            "loss_function": type(criterion).__name__, "seed": RANDOM_SEED,
            "flip_p": FLIP_P, "brightness": BRIGHTNESS, "device": str(DEVICE),
            **info, **scores
        }
        results.append(result)
        histories[name] = history
        # 한 실험마다 summary 업데이트
        pd.DataFrame(results).to_csv(
            save_dir / "summary.csv", index=False, encoding="utf-8-sig"
        )

        # 다음 실험을 위한 모델 및 Optimizer 메모리 정리
        del optimizer, trainable_params, model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # 8. 실험 간 비교 그래프 저장
    results = pd.DataFrame(results)
    for metric in ["accuracy", "precision", "recall", "f1_score", "train_time_sec"]:
        fig = plot_comparison(results, metric)
        fig.savefig(save_dir / ("compare_" + metric + ".png"), dpi=150)
        plt.close(fig)

    for metric in ["loss", "f1_score"]:
        for split in ["train", "val"]:
            fig = plot_curve_comparison(histories, metric, split)
            fig.savefig(save_dir / f"compare_{split}_{metric}_curve.png", dpi=150)
            plt.close(fig)

    # 최종 모델 선택 기준은 Validation Macro F1-score
    print(results.sort_values("best_val_f1_score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    # 위 실험 조건을 모두 직접 지정한 뒤 아래 main() 주석을 해제하세요.
    # main()
    pass
