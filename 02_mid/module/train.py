"""독립 ResNet18 실험 학습. 검증 Macro F1이 최고인 모델 저장."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from data_load import (FitnessDataset, PARTS, DEFAULT_ROOT, DEFAULT_CROPS,
                       DEFAULT_OUTPUT, DEFAULT_MAPPING, load_class_names)
from model import build_model
from early_stopping import EarlyStopping
from preprocessing import CROP_SCHEMA, CROP_SPECS
from metrics import calculate_metrics, save_details, save_curves


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits,labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item()*len(labels)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
    scores = calculate_metrics(y_true,y_pred)
    scores['loss'] = total_loss/len(y_true)
    return scores,y_true,y_pred


def make_loader(root, crops, split, mode, batch_size, mapping=DEFAULT_MAPPING, seed=42):
    dataset = FitnessDataset(root,crops,split,mode,mapping)
    return DataLoader(dataset,batch_size=batch_size,shuffle=(split=='train'),num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def train_model(mode,args,class_names):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader = make_loader(args.root,args.crops,'train',mode,args.batch_size,args.mapping,args.seed)
    val_loader = make_loader(args.root,args.crops,'val',mode,args.batch_size,args.mapping,args.seed)
    model = build_model(len(class_names), pretrained=True, dropout=args.dropout).to(device)
    early_stopper = EarlyStopping(args.patience, args.min_delta) if args.early_stopping else None
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    output = Path(args.output)/mode
    output.mkdir(parents=True,exist_ok=True)
    # 이전 실행의 완료 결과가 중단된 새 학습과 섞이지 않도록 완료 표식 제거.
    (output/'completed.json').unlink(missing_ok=True)
    (Path(args.output)/'comparison.csv').unlink(missing_ok=True)
    # 이전 Test 결과는 삭제하지 않고 별도 보관.
    if (output/'test').exists():
        from uuid import uuid4
        (output/'test').rename(output/('test_previous_'+uuid4().hex[:8]))
    config = {'mode':mode,'class_names':class_names,'seed':args.seed,'epochs':args.epochs,
              'batch_size':args.batch_size,'lr':args.lr,'model':'ResNet18','pretrained':'ImageNet',
              'dropout':args.dropout,'early_stopping':args.early_stopping,
              'patience':args.patience,'min_delta':args.min_delta,
              'crop_schema':CROP_SCHEMA,'crop_specs':CROP_SPECS,
              'train_originals':train_loader.dataset.original_count,
              'train_images':len(train_loader.dataset),'val_images':len(val_loader.dataset),
              'root':str(Path(args.root).resolve()),'crops':str(Path(args.crops).resolve())}
    (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    best_f1, history = -1., []
    stopped_early = False
    best_scores = best_true = best_pred = None
    print(f'[{mode}] device={device}, train={len(train_loader.dataset)}, val={len(val_loader.dataset)}',flush=True)
    for epoch in range(1,args.epochs+1):
        train_scores,_,_ = run_epoch(model,train_loader,criterion,device,optimizer)
        val_scores,true,pred = run_epoch(model,val_loader,criterion,device)
        history.append({'epoch':epoch,**{f'train_{k}':v for k,v in train_scores.items()},
                        **{f'val_{k}':v for k,v in val_scores.items()}})
        pd.DataFrame(history).to_csv(output/'history.csv',index=False)
        print(f"Epoch {epoch:02d}/{args.epochs}: train_loss={train_scores['loss']:.4f}, val_loss={val_scores['loss']:.4f}, val_acc={val_scores['accuracy']:.4f}, val_f1={val_scores['macro_f1']:.4f}",flush=True)
        if val_scores['macro_f1'] > best_f1:
            best_f1 = val_scores['macro_f1']
            best_scores = {'mode':mode,'epoch':epoch,'train_images':len(train_loader.dataset),**val_scores}
            best_true,best_pred = true,pred
            temp = output/'best_model.pth.tmp'
            torch.save(model.state_dict(),temp)
            temp.replace(output/'best_model.pth')
            pd.DataFrame([best_scores]).to_csv(output/'val_metrics.csv',index=False)
        # Best Model은 항상 실제 최고 F1 기준, min_delta는 중단 판단에만 사용.
        if early_stopper is not None and early_stopper(val_scores['macro_f1']):
            stopped_early = epoch < args.epochs
            print(f'Early stopping: epoch {epoch}, best epoch {best_scores["epoch"]}', flush=True)
            break
    save_curves(history,output)
    save_details(best_true,best_pred,output,class_names)
    (output/'completed.json').write_text(json.dumps({'best_epoch':best_scores['epoch'], 'epochs_run':len(history),
                                                     'stopped_early':stopped_early}),encoding='utf-8')
    return best_scores


def save_comparison(output):
    output = Path(output)
    files = [output/m/'val_metrics.csv' for m in PARTS if (output/m/'completed.json').exists()]
    if not files:
        return
    comparison = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    comparison.to_csv(output/'comparison.csv',index=False)
    print(comparison.to_string(index=False))
    print('주의: 별도 실행 결과를 합칠 때 동일한 데이터/학습 설정인지 config.json을 확인하세요.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--crops',type=Path,default=DEFAULT_CROPS)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--mapping',type=Path,default=DEFAULT_MAPPING)
    parser.add_argument('--mode',choices=['three','four',*PARTS],default='three')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--dropout',type=float,default=0.0,help='FC 앞 Dropout 확률 (기본 비활성)')
    parser.add_argument('--early-stopping',action='store_true',help='Validation Macro F1 기준 조기 종료')
    parser.add_argument('--patience',type=int,default=5)
    parser.add_argument('--min-delta',type=float,default=0.0)
    parser.add_argument('--test',choices=list(PARTS),help='저장된 선택 모델만 Test 평가')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('epochs/batch-size/lr는 양수여야 합니다.')
    if not 0 <= args.dropout < 1 or args.patience < 1 or not np.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error('dropout은 0 이상 1 미만, patience는 1 이상, min-delta는 0 이상의 유한수여야 합니다.')
    names = load_class_names(args.mapping)
    if args.test:
        from evaluate import evaluate_test
        evaluate_test(args.test,args,names)
        return
    modes = ['combined','individual','all'] if args.mode=='three' else (list(PARTS) if args.mode=='four' else [args.mode])
    for mode in modes:
        train_model(mode,args,names)
    save_comparison(args.output)


if __name__=='__main__':
    main()
