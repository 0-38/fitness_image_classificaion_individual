"""1단계: Resize 이후 관절 검출. 각 원본의 4종 Crop 좌표를 JSON으로 저장."""
import argparse
import json
from pathlib import Path
import hashlib
from collections import Counter
import torch
from PIL import Image
from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
from torchvision.transforms.functional import to_tensor
from data_load import DEFAULT_ROOT, DEFAULT_CROPS, read_metadata
from preprocessing import FOCUS_IDS, SIZE, CROP_SCHEMA, resize_padding, joint_boxes

SCHEMA = CROP_SCHEMA


def image_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_boxes(root, output, score=0.7, detector=None, device=None):
    if not 0 <= score <= 1:
        raise ValueError('score는 0~1 사이여야 합니다.')
    root, output = Path(root), Path(output)
    df = read_metadata(root)
    rows = df[(df['split']=='train') & df['target_id'].isin(FOCUS_IDS)]
    if rows.empty:
        raise ValueError('Crop 대상 Train 이미지가 없습니다.')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if detector is None:
        detector = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT)
    detector = detector.to(device).eval()
    records, success, failures = [], Counter(), Counter()
    with torch.inference_mode():
        for i, row in enumerate(rows.itertuples(), 1):
            path = root / row.image_path
            with Image.open(path) as img:
                image = resize_padding(img)
            result = detector([to_tensor(image).to(device)])[0]
            if not len(result['scores']):
                failures['no_person'] += 1
            else:
                best = int(result['scores'].argmax().item())
                confidence = float(result['scores'][best].item())
                if confidence < score:
                    failures['low_person_score'] += 1
                else:
                    points = result['keypoints'][best].cpu().numpy()
                    try:
                        boxes = joint_boxes(image, points)
                    except ValueError:
                        failures['invalid_keypoints'] += 1
                    else:
                        records.append({'source_path':row.image_path, 'target_id':row.target_id,
                                        'sha256':image_hash(path), 'person_score':confidence, 'boxes':boxes})
                        success[row.target_id] += 1
            if i % 100 == 0 or i == len(rows):
                print(f'{i}/{len(rows)} 처리, 성공 {len(records)}장', flush=True)
    payload = {'schema':SCHEMA, 'size':SIZE, 'score':score, 'records':records,
               'failures':dict(failures), 'target_count':len(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix+'.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(output)
    for label in FOCUS_IDS:
        total = int((rows['target_id']==label).sum())
        print(f'class {label}: {success[label]}/{total}')
    print('실패 사유:', dict(failures), '| 저장:', output)
    if not records:
        raise RuntimeError('유효한 Crop 좌표가 없습니다.')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_CROPS/'crop_boxes.json')
    parser.add_argument('--score', type=float, default=0.7)
    args = parser.parse_args()
    generate_boxes(args.root, args.output, args.score)


if __name__ == '__main__':
    main()
