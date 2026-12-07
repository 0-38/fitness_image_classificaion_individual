"""선택된 학습 완료 모델의 독립 Test 평가 및 학습 곡선 재생성."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from data_load import (PARTS, DEFAULT_ROOT, DEFAULT_CROPS, DEFAULT_OUTPUT,
                       DEFAULT_MAPPING, load_class_names)
from model import build_model
from metrics import save_details, save_curves
from train import make_loader, run_epoch


def evaluate_test(mode,args,class_names):
    folder = Path(args.output)/mode
    if not (folder/'completed.json').exists():
        raise FileNotFoundError(f'완료된 학습 모델이 없습니다: {folder}. train.py를 먼저 실행하세요.')
    config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    if config['class_names'] != class_names:
        raise ValueError('학습 당시 클래스 순서와 현재 mapping이 다릅니다.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 전체 학습 가중치를 복원하므로 ImageNet 재다운로드 불필요.
    model = build_model(len(class_names), pretrained=False, dropout=config.get('dropout', 0.0))
    model.load_state_dict(torch.load(folder/'best_model.pth',map_location='cpu',weights_only=True))
    model.to(device)
    loader = make_loader(args.root,args.crops,'test',mode,args.batch_size,args.mapping)
    scores,true,pred = run_epoch(model,loader,nn.CrossEntropyLoss(),device)
    output = folder/'test'
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([{'mode':mode,'test_images':len(loader.dataset),**scores}]).to_csv(output/'test_metrics.csv',index=False)
    save_details(true,pred,output,class_names)
    # Test에서 가중치/epoch를 변경하지 않음. 학습 당시 history를 다시 그림.
    save_curves(pd.read_csv(folder/'history.csv'),output)
    print(pd.DataFrame([scores]).to_string(index=False))
    print('저장:',output)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--crops',type=Path,default=DEFAULT_CROPS)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--mapping',type=Path,default=DEFAULT_MAPPING)
    parser.add_argument('--mode',choices=list(PARTS),required=True)
    parser.add_argument('--batch-size',type=int,default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size는 1 이상이어야 합니다.')
    evaluate_test(args.mode,args,load_class_names(args.mapping))


if __name__=='__main__':
    main()
