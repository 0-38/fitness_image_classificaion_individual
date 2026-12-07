import pandas as pd

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

# 데이터 불러오는 함수
class FitnessDataset(Dataset):
    def __init__(self, split="train", transform=None):

        # 1. 데이터 경로 설정
        self.root = Path(__file__).resolve().parent.parent / "fitness_dataset"

        # 2. metadata 불러오기
        df = pd.read_csv(self.root / "metadata.csv")

        # 3. train, val, test 데이터 구분
        self.df = df[df["split"] == split].reset_index(drop=True)

        # 4. 운동 종류와 클래스 개수 저장
        self.class_names = df.sort_values("target_id")["exercise"].drop_duplicates().tolist()

        self.num_classes = len(self.class_names)

        # 5. 전처리 설정
        self.transform = transform

    def __len__(self):

        # 전체 데이터 개수
        return len(self.df)

    def __getitem__(self, idx):

        # 1. metadata에서 한 행 가져오기
        row = self.df.iloc[idx]

        # 2. 이미지 불러오기
        image = Image.open(
            self.root / row["image_path"]
        ).convert("RGB")

        # 3. 정답 라벨 불러오기
        label = int(row["target_id"])

        # 4. 전처리가 설정되어 있다면 적용
        if self.transform is not None:
            image = self.transform(image)

        # 5. 이미지와 정답 반환
        return image, label