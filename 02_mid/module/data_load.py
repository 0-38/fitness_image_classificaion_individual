"""원본 12개 클래스 + Train의 지정 Crop만 로딩."""
from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from preprocessing import resize_padding, build_transform, FOCUS_IDS, PART_NAMES, CROP_SCHEMA

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / 'fitness_re_dataset'
DEFAULT_CROPS = HERE / 'prepared_crops_v2'
DEFAULT_OUTPUT = HERE / 'results_v2'
DEFAULT_MAPPING = HERE / 'class_mapping.csv'
PARTS = {'baseline': (), 'combined': ('combined',),
         'individual': PART_NAMES[1:], 'all': PART_NAMES}


def load_class_names(path=DEFAULT_MAPPING):
    df = pd.read_csv(path).sort_values('target_id')
    if df['target_id'].tolist() != list(range(12)) or df['exercise'].isna().any() or df['exercise'].nunique() != 12:
        raise ValueError('class_mapping.csv에는 ID 0~11과 서로 다른 운동 이름 12개가 필요합니다.')
    return df['exercise'].tolist()


def read_metadata(root):
    path = Path(root) / 'metadata.csv'
    df = pd.read_csv(path)
    required = {'image_path', 'target_id', 'split'}
    if not required.issubset(df.columns) or df[list(required)].isna().any().any():
        raise ValueError(f'{path}: image_path, target_id, split 열과 값이 필요합니다.')
    if not df['target_id'].isin(range(12)).all() or not df['split'].isin(['train','val','test']).all():
        raise ValueError('target_id는 0~11, split은 train/val/test여야 합니다.')
    df['target_id'] = df['target_id'].astype(int)
    df['image_path'] = df['image_path'].astype(str)
    # 같은 파일 경로가 다른 split에 중복되는 경우까지 차단. 이미지 내용/인물 중복은 별도 검사 필요.
    normalized = df['image_path'].map(lambda p: str((Path(root)/p).resolve()))
    if normalized.duplicated().any():
        raise ValueError('metadata에 동일 이미지 경로가 중복되어 있습니다.')
    return df


class FitnessDataset(Dataset):
    def __init__(self, root=DEFAULT_ROOT, crops=DEFAULT_CROPS, split='train', mode='combined', mapping=DEFAULT_MAPPING):
        if split not in ('train','val','test') or mode not in PARTS:
            raise ValueError('split 또는 mode 오류')
        self.root, self.crops = Path(root), Path(crops)
        self.class_names = load_class_names(mapping)
        self.num_classes = len(self.class_names)
        self.df = read_metadata(self.root).query('split == @split').reset_index(drop=True)
        self.samples = [(self.root / r.image_path, r.target_id) for r in self.df.itertuples()]
        self.original_count = len(self.samples)
        if not self.samples:
            raise ValueError(f'{split} 데이터가 없습니다.')
        if split == 'train' and PARTS[mode]:
            manifest = pd.read_csv(self.crops / 'manifest.csv')
            required = ['source_path','target_id','part','image_path','schema']
            if not set(required).issubset(manifest.columns) or manifest[required].isna().any().any() or manifest.empty:
                raise ValueError('Crop manifest가 비었거나 형식이 잘못되었습니다. prepare.py를 다시 실행하세요.')
            if not manifest['schema'].eq(CROP_SCHEMA).all():
                raise ValueError('이전 Crop 방식의 manifest입니다. prepare.py를 다시 실행하세요.')
            if manifest.duplicated(['source_path','part']).any() or manifest['image_path'].duplicated().any():
                raise ValueError('Crop manifest에 중복 항목이 있습니다.')
            valid = set(zip(self.df['image_path'], self.df['target_id']))
            for r in manifest.itertuples():
                if (r.source_path,r.target_id) not in valid or r.target_id not in FOCUS_IDS or r.part not in PART_NAMES:
                    raise ValueError('Crop manifest가 현재 학습 데이터와 일치하지 않습니다.')
            for _, group in manifest.groupby('source_path'):
                if set(group['part']) != set(PART_NAMES):
                    raise ValueError('원본마다 Crop 4종이 모두 있어야 합니다. prepare.py를 다시 실행하세요.')
            for r in manifest[manifest['part'].isin(PARTS[mode])].itertuples():
                self.samples.append((self.crops / r.image_path, int(r.target_id)))
        self.transform = build_transform()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = resize_padding(img)
        return self.transform(image), label
