"""12개 클래스의 성능 지표, 혼동행렬 CSV/PNG, 학습 곡선 저장."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from preprocessing import FOCUS_IDS

LABELS = list(range(12))
ENGLISH_NAMES = ['Y - Exercise','Knee push-up','Dumbbell bent-over row','Dips',
                 'Lying leg raise','Lat pulldown','Rowing machine','Barbell deadlift',
                 'Barbell lunge','Barbell row','Bicycle crunch','Cable crunch']


def calculate_metrics(y_true, y_pred):
    if not len(y_true) or len(y_true) != len(y_pred):
        raise ValueError('정답/예측 개수를 확인하세요.')
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    wrong = sum(cm[i,j] for i in FOCUS_IDS for j in FOCUS_IDS if i != j)
    total = sum(cm[i].sum() for i in FOCUS_IDS)
    return {'accuracy':accuracy_score(y_true,y_pred),
            'precision':precision_score(y_true,y_pred,labels=LABELS,average='macro',zero_division=0),
            'recall':recall_score(y_true,y_pred,labels=LABELS,average='macro',zero_division=0),
            'macro_f1':f1_score(y_true,y_pred,labels=LABELS,average='macro',zero_division=0),
            'focus_f1':f1_score(y_true,y_pred,labels=FOCUS_IDS,average='macro',zero_division=0),
            'focus_confusion_rate':wrong/total if total else float('nan')}


def plot_names(class_names):
    # 한글 폰트가 없는 환경에서는 영문 이름 사용; CSV는 항상 원래 클래스 이름.
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Malgun Gothic','AppleGothic','Noto Sans CJK KR','NanumGothic','NanumSquare','UnDotum','Baekmuk Dotum'):
        if name in fonts:
            return [f'{i} {n}' for i,n in enumerate(class_names)], font_manager.FontProperties(family=name, size=9)
    return [f'{i} {n}' for i,n in enumerate(ENGLISH_NAMES)], font_manager.FontProperties(size=9)


def plot_confusion(matrix, names, path, percent=False):
    labels, font = plot_names(names)
    fig, ax = plt.subplots(figsize=(12,10), layout='constrained')
    # 비율: 0~100%, 개수: 최대 개수까지. 정답 표본 없는 행은 N/A.
    display = np.ma.masked_invalid(matrix.astype(float))
    maximum = 100 if percent else max(1, int(np.max(matrix)))
    cmap = plt.colormaps['Blues'].copy()
    cmap.set_bad('#eeeeee')
    im = ax.imshow(display, cmap=cmap, vmin=0, vmax=maximum)
    fig.colorbar(im, ax=ax, fraction=.045, pad=.03, label='Percent (%)' if percent else 'Images')
    ax.set_xticks(LABELS, labels, rotation=45, ha='right', fontproperties=font)
    ax.set_yticks(LABELS, labels, fontproperties=font)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_title('Confusion matrix — row-normalized (%)' if percent else 'Confusion matrix — counts', pad=14)
    for i in LABELS:
        for j in LABELS:
            value = matrix[i,j]
            label = 'N/A' if not np.isfinite(value) else (f'{value:.1f}%' if percent else str(int(value)))
            ax.text(j,i,label,ha='center',va='center',fontsize=7.5,
                    color='white' if np.isfinite(value) and value > maximum*.55 else '#17233a')
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def save_details(y_true, y_pred, output, class_names):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true,y_pred,labels=LABELS)
    # 행 = 실제 클래스. 각 행의 합을 100%로 정규화.
    totals = cm.sum(axis=1, keepdims=True)
    percent = np.divide(cm*100.0, totals, out=np.full(cm.shape,np.nan), where=totals!=0)
    pd.DataFrame(cm,index=class_names,columns=class_names).to_csv(output/'confusion_matrix.csv',encoding='utf-8-sig',index_label='true/predicted')
    pd.DataFrame(percent,index=class_names,columns=class_names).to_csv(output/'confusion_matrix_percent.csv',encoding='utf-8-sig',index_label='true/predicted',float_format='%.6f',na_rep='N/A')
    report = classification_report(y_true,y_pred,labels=LABELS,target_names=class_names,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(output/'classification_report.csv',encoding='utf-8-sig')
    plot_confusion(cm,class_names,output/'confusion_matrix.png')
    plot_confusion(percent,class_names,output/'confusion_matrix_percent.png',percent=True)


def save_curves(history, output):
    """Learning curve = epoch별 Train/Val Accuracy 및 Macro F1; Loss 별도."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    if df.empty:
        raise ValueError('학습 이력이 없습니다.')
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax, key, label in zip(axes, ('accuracy','macro_f1'), ('Accuracy','Macro F1')):
        for split in ('train','val'):
            ax.plot(df['epoch'],df[f'{split}_{key}'],marker='o',markersize=3,label=split.capitalize())
        ax.set(xlabel='Epoch',ylabel=label,ylim=(0,1.02),title=f'{label} by epoch')
        ax.grid(alpha=.25)
        ax.legend()
        ax.xaxis.get_major_locator().set_params(integer=True)
    fig.suptitle('Learning curves (epoch history)')
    fig.savefig(output/'learning_curve.png',dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4.5),layout='constrained')
    for split in ('train','val'):
        ax.plot(df['epoch'],df[f'{split}_loss'],marker='o',markersize=3,label=split.capitalize())
    ax.set(xlabel='Epoch',ylabel='Cross-entropy loss',title='Loss curve')
    ax.grid(alpha=.25)
    ax.legend()
    ax.xaxis.get_major_locator().set_params(integer=True)
    fig.savefig(output/'loss_curve.png',dpi=180)
    plt.close(fig)
