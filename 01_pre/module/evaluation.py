"""평가 지표와 그래프를 반환. 저장 위치는 실행 파일에서 지정."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

from .modeling import run_epoch


def evaluate(model, loader, criterion, class_names):
    loss, _, y_true, y_pred = run_epoch(model, loader, criterion)
    labels = list(range(len(class_names)))

    # 전체 지표 (클래스별 동일 가중치: macro)
    scores = {
        "test_loss": loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, labels=labels,
                                     average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, labels=labels,
                               average="macro", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, labels=labels,
                             average="macro", zero_division=0),
        "support": len(y_true)
    }

    # 클래스별 precision, recall, f1-score, support
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0
    )
    # accuracy는 단일 값이므로 별도 scores에만 보관
    report.pop("accuracy", None)
    report = pd.DataFrame(report).T
    report["support"] = report["support"].astype(int)

    # 행: 실제 클래스 / 열: 예측 클래스
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    matrix = pd.DataFrame(matrix, index=class_names, columns=class_names)
    return scores, report, matrix


def plot_confusion_matrix(matrix):
    fig, ax = plt.subplots(figsize=(8, 7))
    # 한글 폰트 오류를 피하기 위해 그래프에는 클래스 ID 사용
    display = ConfusionMatrixDisplay(
        matrix.to_numpy(), display_labels=range(len(matrix))
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    return fig


def plot_learning_curve(history, metric):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_" + metric], label="Train")
    ax.plot(history["epoch"], history["val_" + metric], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1-score" if metric == "f1_score" else metric)
    ax.set_title(("Macro F1-score" if metric == "f1_score" else metric.capitalize()) + " Curve")
    ax.set_xticks(history["epoch"])
    ax.legend()
    fig.tight_layout()
    return fig


def plot_comparison(results, metric):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(results["experiment"], results[metric])
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1-score" if metric == "f1_score" else metric)
    ax.set_title(("Macro F1-score" if metric == "f1_score" else metric) + " Comparison")
    if metric in ["accuracy", "precision", "recall", "f1_score"]:
        ax.set_xlim(0, 1)
    fig.tight_layout()
    return fig


def plot_curve_comparison(histories, metric, split):
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, history in histories.items():
        ax.plot(history["epoch"], history[split + "_" + metric], label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1-score" if metric == "f1_score" else metric)
    ax.set_title(split + " " + ("Macro F1-score" if metric == "f1_score" else metric) + " Comparison")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig
