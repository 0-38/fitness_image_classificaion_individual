"""2단계: 저장된 좌표를 이용해 4종 Crop PNG와 manifest를 생성. 기본 실행은 1단계도 포함."""
import argparse
import json
from pathlib import Path
import pandas as pd
from PIL import Image
from data_load import DEFAULT_ROOT, DEFAULT_CROPS, read_metadata
from preprocessing import SIZE, FOCUS_IDS, PART_NAMES, resize_padding, crops_from_boxes
from prepare_crops import SCHEMA, generate_boxes, image_hash


def prepare(root, output, boxes_path=None, reuse_boxes=False, score=0.7):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    boxes_path = Path(boxes_path) if boxes_path else output/'crop_boxes.json'
    if reuse_boxes:
        payload = json.loads(boxes_path.read_text(encoding='utf-8'))
    else:
        payload = generate_boxes(root, boxes_path, score)
    if payload.get('schema') != SCHEMA or payload.get('size') != SIZE:
        raise ValueError('Resize-first 좌표 파일이 아닙니다. 좌표를 다시 생성하세요.')
    df = read_metadata(root)
    valid = set(zip(df.loc[df['split']=='train','image_path'], df.loc[df['split']=='train','target_id']))
    records = payload['records']
    if not records or len({r['source_path'] for r in records}) != len(records):
        raise ValueError('좌표 파일이 비었거나 원본이 중복됩니다.')
    # 먼저 전체 좌표/원본 일치 검사. 이전 데이터의 Crop 재사용 방지.
    for r in records:
        if (r['source_path'],r['target_id']) not in valid or r['target_id'] not in FOCUS_IDS or set(r['boxes']) != set(PART_NAMES):
            raise ValueError('좌표 파일과 현재 Train 데이터 불일치')
        if image_hash(root/r['source_path']) != r['sha256']:
            raise ValueError(f"원본 이미지 변경: {r['source_path']}. 좌표를 다시 생성하세요.")
    # 새 생성 결과는 별도 폴더에 저장해 기존 manifest를 중간에 깨뜨리지 않음.
    from uuid import uuid4
    image_dir = output / ('images_' + uuid4().hex[:12])
    image_dir.mkdir()
    rows = []
    for i,r in enumerate(records):
        with Image.open(root/r['source_path']) as img:
            image = resize_padding(img)
        # 3가지 실험이 공통의 4개 Crop 원본을 재사용함.
        for part,crop in crops_from_boxes(image, r['boxes']).items():
            path = image_dir / f'{i:07d}_{part}.png'
            crop.save(path)
            rows.append({'source_path':r['source_path'], 'target_id':r['target_id'],
                         'part':part, 'image_path':path.relative_to(output).as_posix(),
                         'schema':SCHEMA})
        if (i+1)%100==0 or i+1==len(records):
            print(f'Crop 저장 {i+1}/{len(records)}', flush=True)
    manifest = pd.DataFrame(rows)
    tmp = output/'manifest.csv.tmp'
    manifest.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(output/'manifest.csv')
    print(f'원본 {len(records)}장 성공, Crop {len(rows)}장 저장: {output}')
    print(manifest.groupby(['target_id','part']).size())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--crops', type=Path, default=DEFAULT_CROPS)
    parser.add_argument('--boxes', type=Path)
    parser.add_argument('--reuse-boxes', action='store_true')
    parser.add_argument('--score', type=float, default=0.7)
    args = parser.parse_args()
    prepare(args.root, args.crops, args.boxes, args.reuse_boxes, args.score)


if __name__ == '__main__':
    main()
