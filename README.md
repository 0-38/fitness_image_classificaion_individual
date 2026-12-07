# Project 2 | 피트니스 운동 이미지 분류 및 학습 전략 비교

> **Fitness Exercise Image Classification with ResNet18 & Pose-guided Augmentation**  
> AI Hub의 피트니스 자세 이미지에서 선정한 12개 운동을 RGB 이미지 한 장으로 분류하고, ImageNet 전이학습, 이미지 전처리, 관절 중심 증강 및 사람 영역 검출 전략을 단계적으로 비교한 컴퓨터 비전 프로젝트입니다.

## 프로젝트 핵심 결과

- 초기 학습 전략 비교에서 Full Fine-tuning의 Validation Macro F1은 **0.9033**, Training from Scratch는 **0.7821**을 기록했습니다.
- 오류 분석에서 덤벨 벤트오버 로우, 바벨 데드리프트, 바벨 로우에 오분류가 집중되는 현상을 확인했습니다. 이를 바탕으로 세 클래스에 관절 영역 중심의 증강을 적용했습니다.
- 중간 실험에서는 Keypoint R-CNN 기반 4종 관절 Crop을 모두 사용하는 `all` 방식이 검증 Macro F1 **0.8398**, Test Macro F1 **0.7839**를 기록했습니다.
- 최종 단계에서는 YOLO11n-pose로 사람 영역을 추출하고 CSV의 관절 좌표를 활용한 선택적 증강, 320×320 Letterbox, ResNet18 Full Fine-tuning을 적용했습니다. `r1.2`가 최종 단계의 세 실험 중 가장 높은 **Validation Macro F1 0.9350 / Accuracy 94.39%**를 기록했습니다.
- 최종 단계의 독립 Test 평가는 저장되어 있지 않으므로, 0.9350은 Test 성능이 아닌 검증 성능이며 배포 성능으로 해석하지 않습니다.

---

## 1. 프로젝트 개요

### 1-1. 프로젝트 배경 및 목적

피트니스 서비스에서는 여러 운동 장면이 사진과 영상 형태로 축적됩니다. 이러한 이미지에서 운동 종류를 자동으로 구분할 수 있다면 운동 콘텐츠의 자동 태깅, 운동별 이미지 검색 및 분류, 콘텐츠 관리 등을 지원할 수 있습니다.

그러나 같은 운동이라도 카메라 방향, 수행자, 동작 진행 단계, 조명, 운동 기구 및 배경이 달라지고, 서로 다른 운동도 특정 순간에는 매우 비슷한 신체 형태를 보입니다. 특히 허리를 숙여 수행하는 로우 계열과 데드리프트는 정지 이미지에서 유사하게 나타날 수 있습니다.

본 프로젝트는 단순히 분류 모델을 학습하는 것에 그치지 않고, 동일 계열 모델의 학습 전략을 비교하고 오분류를 분석하여 개선 가설을 수립한 뒤, 신체 영역과 관절 정보를 활용한 데이터 증강을 실험하는 것을 목표로 합니다.

### 1-2. 문제 정의

| 항목 | 내용 |
|---|---|
| 문제 유형 | 단일 라벨 다중 클래스 이미지 분류 (Multiclass Classification) |
| 입력 | 운동 중인 사람을 포함한 RGB 이미지 (원본 384×216) |
| 출력 | 12개 운동 중 하나의 클래스 ID (`0`~`11`) |
| 정답 | `metadata.csv`의 `target_id`, `class_mapping.csv`의 운동명 |
| 필수 모델 | ResNet18, ImageNet 사전학습 가중치 (Scratch는 비교를 위한 무작위 초기화) |
| 보조 모델 | Keypoint R-CNN ResNet50 FPN, YOLO11n-pose |
| 우선 평가 지표 | Macro F1-score |
| 보조 평가 지표 | Accuracy, Macro Precision/Recall, 클래스별 F1, 혼동행렬, 학습 시간 |
| 사용 데이터 | AI Hub ‘피트니스 자세 이미지’ 기반 교육용 12개 운동 데이터셋 |
| 개발 환경 | Python, Jupyter Notebook, PyTorch, torchvision, Ultralytics, CUDA 실행 기록 |

**과제 범위:** 운동 종류 분류만 수행합니다. 자세의 정확성, 반복 횟수, 운동 수행 적절성, 부상 위험, 의료적 판단은 이 모델의 예측 대상이 아닙니다. 관절 좌표는 이미지 Crop에 활용하며 최종 분류기의 별도 수치 입력으로 사용하지 않습니다.

### 1-3. 전체 수행 흐름

```mermaid
flowchart TD
    A[데이터 로드 및 EDA] --> B[ResNet18 학습 전략 비교]
    B --> C[전처리 3종 × 증강 4종 비교]
    C --> D[혼동행렬·Confidence·Grad-CAM 오류 분석]
    D --> E[오분류 집중 3개 클래스 선정]
    E --> F[Keypoint R-CNN 관절 Crop 비교]
    F --> G[YOLO 사람 영역 Crop 및 CSV 관절 Crop]
    G --> H[최종 단계 3종 실험 비교]
    H --> I[검증 기준 r1.2 우선 후보 선정]
    I --> J[향후 독립 Test 및 서비스 검증]
```

## 2. 프로젝트 구조

압축 파일에 포함된 `git/`을 저장소 루트로 간주했습니다. `readme_assets/`는 기존 Notebook에 저장된 그래프와 중간 실험 결과 PNG를 추출하여 README용으로 추가한 폴더입니다.

```text
 git/
 ├── Project2_README.md                         # 본 문서 (README.md로 변경 가능)
 ├── readme_assets/                             # README용 실제 결과 그래프
 ├── 01_pre/                                   # 초기 데이터 분석 및 학습 전략
 │   ├── data_preprocessing/
 │   │   ├── 01_data_load.ipynb
 │   │   ├── 01_re_data_load.ipynb
 │   │   ├── 02_data_EDA.ipynb
 │   │   └── error_analysis_basic.ipynb
 │   ├── model/
 │   │   ├── 01_feature_extraction.ipynb
 │   │   ├── 02_partial_fine-tuning.ipynb
 │   │   ├── 03_full_fine-tuning.ipynb
 │   │   ├── 03_full_fine-tuning_error_analysis.ipynb
 │   │   └── 04_scratch.ipynb
 │   └── module/
 │       ├── data_load.py
 │       ├── preprocessing.py
 │       ├── modeling.py
 │       ├── evaluation.py
 │       └── main.py
 ├── 02_mid/                                   # 관절 기반 Crop 실험
 │   ├── model/
 │   │   ├── 01_patial_fine_tuning_paths.ipynb
 │   │   └── results_partial/
 │   │       ├── comparison.csv
 │   │       ├── all/                           # best_model.pth, config, history, 지표, test/
 │   │       ├── combined/
 │   │       └── individual/
 │   └── module/
 │       ├── data_load.py
 │       ├── preprocessing.py
 │       ├── prepare.py
 │       ├── prepare_crops.py
 │       ├── model.py
 │       ├── train.py
 │       ├── early_stopping.py
 │       ├── metrics.py
 │       └── evaluate.py
 └── 03_final/                                 # YOLO 기반 개선 실험
     ├── r1.2_yolo_pose_3class.ipynb
     ├── r1.3_original_person_waist_wrist.ipynb
     └── r1.4_yolo_pose_3class_tuning.ipynb
```

> 원본 이미지와 `metadata.csv`, 초기 모델 가중치, 최종 단계 `best.pt`, Streamlit 앱 코드, VLM 호출 코드, 환경 잠금 파일은 이 압축본에서 확인되지 않았습니다. 중간 실험의 세 가중치와 평가 CSV/PNG는 포함되어 있습니다. `class_mapping.csv`, `keypoints.csv`, `pose_conditions.csv`는 프로젝트에 별도 제공된 자료입니다. `__pycache__`는 설명에서 제외했습니다.

## 3. 데이터셋 및 탐색적 데이터 분석 (EDA)

### 3-1. 데이터 구성 및 분할

초기 데이터셋과 재구성 데이터셋의 이미지 수는 동일하지 않습니다. 실험별로 해당 시점의 데이터 로더 출력에 기록된 수치를 사용합니다.

| 구분 | Train | Validation | Test | 합계 |
|---|---:|---:|---:|---:|
| 초기 `fitness_dataset` (EDA/모델 로더) | 8,144 | 1,440 | 1,432 | 11,016 |
| 재구성 `fitness_re_dataset` (JPG 파일 검색) | 8,113 | 1,426 | 1,424 | 10,963 |
| 중간 실험 데이터 로더 (실제 사용 원본) | 8,113 | 1,426 | 1,423 | 10,962 |
| 최종 단계 실험 사용 원본 | 8,113 | 1,426 | 미사용 | 9,539 |

재구성 데이터 로드 Notebook의 기록상 메타데이터는 10,965행, 이미지 연결 성공은 10,962행, 실패는 3행입니다. JPG 파일 수와 실제 연결된 행 수가 일치하지 않으므로 단순 파일 개수보다 학습 로더의 실제 표본 수를 우선합니다. 재구성의 전체 제거 기준 및 세 행의 상세 사유는 압축본만으로 확정할 수 없습니다.

![초기 데이터 분할](./figures/dataset_split.png)

### 3-2. 클래스별 데이터 분포

| ID | 운동 종류 | 초기 Train | 초기 Val | 초기 Test | 재구성 Train | 재구성 Val |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Y - Exercise | 320 | 64 | 64 | 313 | 62 |
| 1 | 니푸쉬업 | 800 | 160 | 160 | 800 | 160 |
| 2 | 덤벨 벤트오버 로우 | 800 | 160 | 160 | 784 | 152 |
| 3 | 딥스 | 896 | 128 | 128 | 896 | 128 |
| 4 | 라잉 레그 레이즈 | 640 | 128 | 128 | 640 | 128 |
| 5 | 랫풀 다운 | 888 | 128 | 128 | 888 | 128 |
| 6 | 로잉머신 | 1,120 | 160 | 160 | 1,120 | 160 |
| 7 | 바벨 데드리프트 | 800 | 160 | 160 | 798 | 158 |
| 8 | 바벨 런지 | 800 | 160 | 160 | 800 | 160 |
| 9 | 바벨 로우 | 312 | 64 | 64 | 306 | 62 |
| 10 | 바이시클 크런치 | 320 | 64 | 64 | 320 | 64 |
| 11 | 케이블 크런치 | 448 | 64 | 56 | 448 | 64 |
| **합계** | | **8,144** | **1,440** | **1,432** | **8,113** | **1,426** |

![초기 학습 데이터 클래스 분포](./figures/train_distribution.png)

초기 Train의 로잉머신(1,120장)과 바벨 로우(312장)는 약 3.59배의 표본 수 차이가 있습니다. Accuracy만으로는 소수 클래스의 낮은 성능이 가려질 수 있으므로 클래스별 F1을 동일한 가중치로 평균하는 Macro F1을 우선합니다. 관절 증강은 전체 클래스 균등 증강이 아니라 오류가 집중된 클래스 2, 7, 9를 대상으로 합니다.

### 3-3. 메타데이터 및 관절 데이터

| 파일 | 주요 필드 | 활용 |
|---|---|---|
| `metadata.csv` | `image_id`, `image_path`, `split`, `target_id`, `exercise` | 이미지-정답 연결, 기존 분할 유지 |
| `metadata.csv` | `person_id`, `source_subject_id`, `clip_id`, `camera`, `frame_no`, `state_code`, `equipment`, `pose` | 수행자/클립 및 카메라 관점 분석 |
| `metadata.csv` | `width`, `height`, `file_size_bytes` | 이미지 규격·파일 확인 |
| `class_mapping.csv` | `target_id`, `exercise` | 12개 클래스 순서 고정 |
| `keypoints.csv` | `joint_name`, `x_original`, `y_original`, `x_resized_estimate`, `y_resized_estimate`, `point_status`, `coordinate_status` | 관절 위치 검증, 최종 단계의 Crop 좌표 계산 |
| `pose_conditions.csv` | `condition_name`, `condition_value`, `condition_value_bool`, `annotation_scope` | 자세 조건 메타데이터; 현재 분류 학습에는 사용하지 않음 |

`pose_conditions.csv`는 `source_clip` 수준의 자세 조건을 포함하므로 개별 이미지의 자세 정답으로 자동 간주하지 않습니다. `keypoints.csv`의 리사이즈 좌표는 추정값이며 EXIF 보정 여부가 검증되지 않았다는 상태가 기록되어 있어 시각적 검토가 필요합니다.

### 3-4. 데이터 누수 방지

- `split`을 기준으로 기존 Train / Validation / Test 구분을 유지합니다.
- 최종 단계 Notebook은 `person_id`, `clip_id`별 split 종류가 한 개 이하인지 `assert`로 검사하고 Train/Val의 `image_id` 중복 여부를 확인합니다.
- 관절 Crop 및 랜덤 증강은 Train에만 추가하며 평가 이미지의 정답 라벨을 증강 대상 선택에 이용하지 않습니다.
- 사람 검출 기반 전처리는 실험에 따라 Train/Val 모두 적용하거나 Train에만 추가합니다. 평가 시에도 학습한 모델이 기대하는 입력 방식과 일치해야 합니다.
- 초기 단계에서는 모든 조합의 Test 결과까지 저장했으므로, 해당 Test는 완전히 블라인드한 최종 평가와 동일하게 해석할 수 없습니다.

## 4. 개발 환경 및 실행 방법

### 4-1. 환경 설치

압축본에 `pyproject.toml`, `uv.lock`, `.python-version`, `requirements.txt`가 없으므로 아래 명령은 확인한 import를 기반으로 제안하는 재현용 환경입니다. 실제 학습 당시 패키지 버전은 확인되지 않았습니다.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux에서는 source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pandas pillow matplotlib scikit-learn ultralytics jupyter ipykernel tqdm
python -m ipykernel install --user --name fitness-cv --display-name "Python (fitness-cv)"
```

GPU 환경의 PyTorch는 CUDA 호환 버전을 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에 맞게 설치합니다. ImageNet, Keypoint R-CNN, YOLO 가중치가 로컬에 없으면 최초 실행 시 다운로드가 필요합니다. Batch Size는 32에서 시작하고 GPU 메모리가 부족하면 16 또는 8로 조정합니다. VS Code/Jupyter에서 `fitness-cv` 커널을 선택합니다.

### 4-2. 데이터 준비

아래 데이터 폴더는 압축본에 존재하지 않으며 별도로 준비해야 합니다. `metadata.csv`의 `image_path`는 데이터셋 루트에 대한 상대 경로여야 합니다.

```text
fitness_dataset/ 또는 fitness_re_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── metadata.csv
├── class_mapping.csv
├── keypoints.csv
└── pose_conditions.csv
```

데이터 출처: [AI Hub](https://www.aihub.or.kr/)에서 ‘피트니스 자세 이미지’ 검색. 교육용으로 구성된 12개 클래스의 파일 및 기존 분할 메타데이터를 준비합니다. 원본 데이터의 이용 조건을 확인하고 허가 없이 이미지 전체를 공개 저장소에 올리지 않습니다.

### 4-3. Notebook 실행 순서

| 단계 | 파일 | 실행 내용 |
|---|---|---|
| 1 | [01_data_load](01_pre/data_preprocessing/01_data_load.ipynb) / [01_re_data_load](01_pre/data_preprocessing/01_re_data_load.ipynb) | 이미지 경로, 메타데이터 연결 및 카메라별 시각화 |
| 2 | [02_data_EDA](01_pre/data_preprocessing/02_data_EDA.ipynb) | 분할/클래스 분포 분석 및 이미지 확인 |
| 3 | [Feature Extraction](01_pre/model/01_feature_extraction.ipynb) | FC만 학습하는 전이학습 |
| 4 | [Partial Fine-tuning](01_pre/model/02_partial_fine-tuning.ipynb) | layer4 및 FC 학습 |
| 5 | [Full Fine-tuning](01_pre/model/03_full_fine-tuning.ipynb) / [Scratch](01_pre/model/04_scratch.ipynb) | 전체 학습 비교 |
| 6 | [error_analysis_basic](01_pre/data_preprocessing/error_analysis_basic.ipynb) | 학습 모델 오류 분석 |
| 7 | [01_patial_fine_tuning_paths](02_mid/model/01_patial_fine_tuning_paths.ipynb) | Keypoint R-CNN Crop 생성, 3가지 증강 비교 및 Test 평가 |
| 8 | [r1.2](03_final/r1.2_yolo_pose_3class.ipynb) | YOLO 사람 Crop + 3개 클래스 관절 Crop |
| 9 | [r1.3](03_final/r1.3_original_person_waist_wrist.ipynb) | 원본 + 사람 Crop + 허리·손목 Crop |
| 10 | [r1.4](03_final/r1.4_yolo_pose_3class_tuning.ipynb) | r1.2 계열의 50 Epoch 학습 비교 |

**경로 수정에 유의:** 초기 모듈 `01_pre/module/data_load.py`는 `01_pre/fitness_dataset`을 기대합니다. 초기 모델 Notebook은 `ROOT.name == "modeling"`만 처리하므로 현재 압축본의 `model/`에서 실행할 때는 `ROOT = Path.cwd().parent` 등으로 `01_pre`를 명시하거나 `01_pre`를 작업 디렉터리로 설정합니다. EDA의 일부 셀과 오류 분석에는 작성자의 Windows 절대 경로가 있어 수정이 필요합니다. 중간 단계는 `02_mid`를 프로젝트 루트로 실행하고 `02_mid/fitness_re_dataset`, `02_mid/module/class_mapping.csv`를 준비합니다. 최종 Notebook은 `DATA_DIR = Path('../fitness_re_dataset').resolve()`를 실제 데이터셋 위치로 바꾸고, 실험마다 별도 `OUT_DIR`을 지정합니다. 기존 출력 파일이 덮어쓰이지 않도록 주의합니다.

### 4-4. 결과 저장

- 초기: `results/<학습 전략>/<전처리_증강>/` 아래 `best_model.pth`, 실험별 평가 및 학습 기록을 저장하는 코드가 있습니다.
- 중간: `02_mid/model/results_partial/{combined,individual,all}/`에 가중치, `history.csv`, `config.json`, `val_metrics.csv`, 클래스별 평가 및 혼동행렬이 포함됩니다. `all/test/`에 Test 결과가 포함됩니다.
- 최종: Notebook의 `OUT_DIR` 아래 `best.pt`, `history.csv`, `summary.csv`, `classification_report.csv`, `val_predictions.csv`, `person_crop_boxes.csv`, `learning_curves.png`, `confusion_matrix.png` 등을 저장하도록 구현되어 있습니다. 최종 가중치 파일 자체는 압축본에 없습니다.

## 5. 초기 실험 — ResNet18 학습 전략 및 전처리 비교

### 5-1. 모델 선정 및 학습 전략

ResNet18은 잔차 연결을 사용하는 CNN으로, 비교적 가벼운 구조를 이용해 여러 실험 조건을 비교하기 적합합니다. ImageNet에서 학습한 일반 시각 특징을 운동 이미지에 전이하며 최종 FC 출력 차원을 12개로 변경합니다.

| 전략 | 초기 가중치 | 학습 범위 | 학습 가능 파라미터 수 |
|---|---|---|---:|
| Training from Scratch | 무작위 | 전체 | 11,182,668 |
| Feature Extraction | ImageNet | `fc` | 6,156 (구조상 계산) |
| Partial Fine-tuning | ImageNet | `layer4`, `fc` | 8,399,884 |
| Full Fine-tuning | ImageNet | 전체 | 11,182,668 |

전체 파라미터 수는 동일하며 초기 12-class ResNet18 구조를 기준으로 합니다. 초기 `modeling.py`에서는 동결 레이어의 BatchNorm도 평가 모드로 유지합니다.

### 5-2. 공통 학습 조건

| 항목 | 설정 |
|---|---|
| 사전학습 가중치 | `ResNet18_Weights.IMAGENET1K_V1` (Scratch 제외) |
| Seed | 42 |
| Epoch | 10 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss | CrossEntropyLoss |
| Checkpoint 선정 | Validation Macro F1 최고 Epoch |
| 공통 변환 | RGB → Tensor → ImageNet Normalize |
| 정규화 평균 | (0.485, 0.456, 0.406) |
| 정규화 표준편차 | (0.229, 0.224, 0.225) |

### 5-3. 전처리 및 증강 조합

| 전처리 | 처리 과정 | 고려사항 |
|---|---|---|
| `resize` | 384×216 → 224×224 직접 Resize | 연산량 감소, 종횡비 왜곡 가능 |
| `padding` | 위/아래에 검은색 84px씩 추가 → 384×384 | 신체 비율과 원본 해상도 보존, 연산량 증가 |
| `resize_padding` | 224×126 비율 유지 Resize 후 상하 49px Padding → 224×224 | 비율 보존과 입력 크기 감소 |

| 증강 | Train 변환 |
|---|---|
| `none` | 랜덤 증강 없음 |
| `flip` | RandomHorizontalFlip(p=0.5) |
| `brightness` | ColorJitter(brightness=0.3) |
| `flip_brightness` | 좌우 반전 + 밝기 변화 |

각 학습 전략마다 3×4=12개 조합을 학습하여 총 48개 조건을 비교했습니다. 평가 데이터에는 해당 전처리와 정규화만 적용합니다.

### 5-4. 학습 전략별 대표 결과 (Validation 기준 선정)

| 학습 전략 | 최적 전처리/증강 | Best Epoch | Val Macro F1 | Test Macro F1 | Test Macro Precision | Test Macro Recall | 학습·검증 시간 |
|---|---|---:|---:|---:|---:|---:|---:|
| Scratch | `padding_flip` | 7 | 0.7821 | 0.7389 | 0.7666 | 0.7321 | 22.49분 |
| Feature Extraction | `resize_brightness` | 10 | 0.7241 | 0.6424 | 0.6790 | 0.6638 | 14.36분 |
| Partial Fine-tuning | `padding_none` | 8 | 0.8827 | 0.8800 | 0.8878 | 0.8784 | 16.84분 |
| Full Fine-tuning | `padding_flip_brightness` | 10 | **0.9033** | 0.8712 | 0.8773 | 0.8742 | 22.54분 |

시간은 Notebook의 `train_time_sec`를 분으로 변환한 값으로 10 Epoch 학습 및 검증 전체 시간입니다. Best Epoch에서 학습을 종료한 시간이 아니며 Test 평가와 전체 튜닝 시간은 포함되지 않습니다. 세부 GPU 모델 및 동일한 하드웨어 여부는 확인되지 않아 시간 비교는 참고용입니다.

Full Fine-tuning은 Scratch 대표 조건 대비 검증 Macro F1이 약 0.1212 (12.12%p) 높았습니다. Partial Fine-tuning은 Full보다 검증 성능이 낮지만 해당 대표 조건의 Test F1과 학습 시간이 더 양호합니다. 전략마다 최적 전처리도 다르므로 성능 차이를 초기 가중치 또는 동결 여부만의 효과로 단정할 수 없습니다.

### 5-5. 전체 48개 조건의 Validation Macro F1

| 전처리 + 증강 | Scratch | Feature Extraction | Partial | Full |
|---|---:|---:|---:|---:|
| resize_none | 0.7248 | 0.7191 | 0.8463 | 0.8623 |
| resize_flip | 0.7760 | 0.7145 | 0.8482 | 0.8640 |
| resize_brightness | 0.7207 | **0.7241** | 0.8572 | 0.8780 |
| resize_flip_brightness | 0.7398 | 0.7079 | 0.8581 | 0.8897 |
| padding_none | 0.6770 | 0.6314 | **0.8827** | 0.8853 |
| padding_flip | **0.7821** | 0.6303 | 0.8637 | 0.8970 |
| padding_brightness | 0.7559 | 0.6335 | 0.8718 | 0.8820 |
| padding_flip_brightness | 0.7700 | 0.6288 | 0.8541 | **0.9033** |
| resize_padding_none | 0.7523 | 0.6996 | 0.8176 | 0.8689 |
| resize_padding_flip | 0.7736 | 0.6770 | 0.8196 | 0.8558 |
| resize_padding_brightness | 0.7599 | 0.6852 | 0.8334 | 0.8779 |
| resize_padding_flip_brightness | 0.7617 | 0.6658 | 0.8182 | 0.8600 |

**해석:** 랜덤 증강이나 Padding이 모든 모델에서 일관되게 유리하지는 않습니다. Feature Extraction에서는 고정 특징만으로 운동별 차이를 표현하기 어려웠을 가능성이 있고, Full Fine-tuning에서는 운동 도메인에 맞는 특징을 전체적으로 조정할 수 있었습니다. 이는 결과를 바탕으로 한 해석이며 독립적인 인과 검증은 아닙니다.

## 6. 오류 분석 및 개선 가설

### 6-1. 오류 분석 목적과 방법

[error_analysis_basic.ipynb](01_pre/data_preprocessing/error_analysis_basic.ipynb)는 `full_fine_tuning/padding_flip_brightness/best_model.pth`를 불러와 기존 Validation 이미지 1,440장을 분석합니다. 재학습 없이 전체 예측, 클래스별 성능, 혼동행렬, 방향별 오분류, Confidence, Top-3 Accuracy, 예측 Margin 및 Grad-CAM을 확인합니다.

| 분석 항목 | 확인 내용 |
|---|---|
| 클래스별 F1 / Recall | 성능이 낮은 운동과 실제 클래스별 누락 비율 |
| Confusion Matrix | 정답 운동이 어떤 운동으로 오분류되는지 |
| Confidence | Softmax 최댓값 및 높은 확신의 오분류 |
| Margin | Top-1과 Top-2 예측 확률 차이 |
| Top-3 Accuracy | 실제 정답이 상위 3개 후보 안에 포함되는 비율 |
| Grad-CAM | `layer4[-1]`의 클래스별 활성화 영역 탐색 |
| 관절·메타데이터 | 오분류 이미지의 관절 위치 및 수행자·클립별 오류 비교 코드 |

| 지표 | 오류 분석 Notebook 저장 결과 |
|---|---:|
| 평가 이미지 | 1,440 |
| 정분류 | 1,242 |
| 오분류 | 198 (13.75%) |
| Accuracy | 0.8625 |
| Macro F1 | 0.8548 |
| Weighted F1 | 0.8680 |
| Top-3 Accuracy | 0.9826 |
| Confidence ≥ 0.90 오분류 | 77 |

주의: 오류 분석 Notebook은 320×320 평균색 Letterbox를 사용하지만 초기 Full Fine-tuning 최적 조건의 `padding`은 384×384 검은색 Padding입니다. 따라서 0.8548은 초기 학습 표의 0.9033을 그대로 재현한 지표가 아니라 별도 추론 설정의 오류 분석 결과입니다. 전처리 일치 여부를 재검토해야 합니다.

![오류 분석 혼동행렬](./figures//baseline_confusion.png)

### 6-2. 핵심 오분류 클래스 선정

| 클래스 | Precision | Recall | F1 | 오분류 수 | 실제 클래스 대비 오류율 |
|---|---:|---:|---:|---:|---:|
| 바벨 로우 | 0.2957 | 0.5312 | 0.3799 | 30/64 | 46.88% |
| 덤벨 벤트오버 로우 | 0.7759 | 0.5625 | 0.6522 | 70/160 | 43.75% |
| 바벨 데드리프트 | 0.7284 | 0.7375 | 0.7329 | 42/160 | 26.25% |

세 클래스에서 총 142건의 오류가 발생하여 전체 198건의 약 71.72%를 차지했습니다.

| 실제 운동 → 예측 운동 | 오류 건수 | 실제 클래스 대비 비율 |
|---|---:|---:|
| 덤벨 벤트오버 로우 → 바벨 로우 | 50 | 31.25% |
| 바벨 데드리프트 → 바벨 로우 | 31 | 19.38% |
| 딥스 → 바벨 데드리프트 | 23 | 17.97% |
| 덤벨 벤트오버 로우 → 바벨 런지 | 17 | 10.63% |
| 바벨 로우 → 덤벨 벤트오버 로우 | 14 | 21.88% |
| 바벨 데드리프트 → 덤벨 벤트오버 로우 | 11 | 6.88% |
| 바벨 로우 → 바벨 데드리프트 | 11 | 17.19% |

![주요 오분류 조합](readme_assets/baseline_confusion_pairs.png)

![클래스별 F1](readme_assets/baseline_class_f1.png)

### 6-3. 개선 가설 및 실험 설계

| 가설 | 확인하고자 한 방법 |
|---|---|
| 유사 운동의 허리 기울기, 손목 위치, 무릎 각도 차이가 구분에 도움이 될 수 있다. | 신체 관절을 기준으로 관심 영역 Crop을 추가한다. |
| 작은 원본에서 사람보다 배경이 크게 나타나면 운동 특징이 희석될 수 있다. | 사람 검출 후 Margin을 포함한 Crop을 이용한다. |
| 일반적인 랜덤 증강만으로 세 운동의 특징 차이를 충분히 강화하기 어렵다. | 오류 집중 클래스에 선택적 랜덤 증강 및 관절 Crop을 적용한다. |
| 국소 영역을 지나치게 강조하면 운동 기구와 전신 문맥이 손실될 수 있다. | 원본, 사람 Crop, 국소 Crop의 조합을 비교한다. |

Grad-CAM과 Confidence는 모델의 판단을 탐색하는 도구이며 정확한 오분류 원인을 증명하지 않습니다. 오류 분석의 관절 시각화 셀은 저장된 출력에서 `keypoints.csv 없음 또는 오분류 없음`으로 생략되었으므로 실제 관절 오차 검증 완료로 해석하지 않습니다.

## 7. 중간 실험 — Keypoint R-CNN 기반 관절 영역 증강

### 7-1. 실험 목적 및 파이프라인

전체 12개 클래스 원본을 유지하면서 오류가 집중된 Train의 세 클래스(2, 7, 9)에 한해 관절 영역 Crop을 추가합니다. 초기의 단순 밝기/반전 증강과 달리 운동 종류를 구분할 가능성이 있는 신체 영역의 정보를 확대하여 학습시키는 접근입니다.

```mermaid
flowchart LR
    A[Train RGB 원본] --> B[224 Letterbox]
    B --> C[대상 클래스 2·7·9]
    C --> D[Keypoint R-CNN]
    D --> E[COCO 17개 관절]
    E --> F[Combined·Torso·Wrist·Knee]
    F --> G[224 Letterbox 및 Normalize]
    B --> H[원본 유지]
    G --> I[ResNet18 Partial Fine-tuning]
    H --> I
```

`prepare_crops.py`는 Resize/Padding을 먼저 적용한 뒤 `KeypointRCNN_ResNet50_FPN_Weights.DEFAULT`로 관절을 검출합니다. 사람 검출 점수 0.7 이상인 최고 점수 인스턴스의 관절 좌표로 Crop을 계산하며, 좌표 범위·유효성 확인 후 JSON에 박스와 원본 파일 SHA-256을 저장합니다. `prepare.py`가 Crop 이미지를 준비합니다. 원본과 Crop 모두 224×224로 입력하며 ImageNet 평균색에 가까운 RGB `(124,116,104)`로 Padding합니다.

| Crop 유형 | COCO 0-based 관절 인덱스 | Margin |
|---|---|---:|
| Combined | 5~16 (어깨, 팔, 엉덩이, 무릎, 발목) | 25% |
| Torso | 5, 6, 11, 12 (양 어깨·엉덩이) | 20% |
| Wrist | 9, 10 (양 손목) | 50% |
| Knee | 13, 14 (양 무릎) | 50% |

Crop은 최소 32px의 박스를 확보하고 이미지 범위 안으로 제한합니다. 이 단계의 Torso는 최종 단계에서 CSV의 단일 `Waist` 점을 사용하는 방식과 다릅니다.

### 7-2. 비교 실험 및 설정

| 실험 | Train 구성 | 추가 Crop | Train 총수 |
|---|---|---:|---:|
| Combined | 원본 + 통합 Crop | 1,888 | 10,001 |
| Individual | 원본 + Torso/Wrist/Knee | 5,664 | 13,777 |
| All | 원본 + 4종 Crop 전부 | 7,552 | 15,665 |

세 실험은 원본 Train 8,113장, Val 1,426장을 공유하며 Val/Test에는 추가 Crop을 넣지 않습니다. Train 대상 원본 수는 784+798+306=1,888장입니다.

| 항목 | 공통 설정 |
|---|---|
| 모델 | ImageNet ResNet18 Partial Fine-tuning (`layer4`, `fc`) |
| 입력 | 224×224 Letterbox |
| Seed / Batch Size | 42 / 32 |
| Epoch | 20 |
| Optimizer | AdamW |
| LR / Weight Decay | 0.0003 / 0.0001 |
| Dropout | 0.0 |
| Early Stopping | 비활성화 (`patience=5` 설정은 사용되지 않음) |
| Checkpoint | Validation Macro F1 최고 Epoch |

### 7-3. Validation 결과

| 실험 | Best Epoch | Accuracy | Macro Precision | Macro Recall | Macro F1 | Focus F1 | Focus Confusion Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 7 | **0.8541** | 0.8487 | **0.8353** | **0.8398** | 0.5150 | 39.52% |
| Individual | 7 | 0.8457 | **0.8506** | 0.8317 | 0.8353 | 0.5210 | 41.67% |
| Combined | 20 | 0.8415 | 0.8486 | 0.8307 | 0.8318 | **0.5419** | **39.25%** |

`Focus F1`은 대상 클래스 2, 7, 9의 Macro F1입니다. `Focus Confusion Rate`는 실제 대상 클래스 표본 중 다른 대상 클래스로 잘못 예측된 건수의 비율이며, 대상 클래스 밖으로의 오분류까지 포함하는 전체 오류율은 아닙니다.

Combined는 대상 클래스 지표가 가장 좋지만 전체 Macro F1 기준에서는 All이 최고였습니다. 따라서 저장된 Notebook은 All을 선택하여 Test를 평가했습니다. 초기 단계와는 데이터셋, 입력 크기, 학습률 및 학습 전략이 다르므로 단순히 Crop 자체가 성능을 하락시켰다고 결론 내릴 수 없습니다. 중간 단계 내부에서도 무증강 동일 조건 대조군의 저장 결과는 확인되지 않습니다.

![All 실험 학습 곡선](readme_assets/mid_all_learning_curve.png)

![All 실험 검증 혼동행렬](readme_assets/mid_all_confusion_matrix_percent.png)

### 7-4. 중간 All 모델의 Test 평가

| Test 표본 | Accuracy | Macro Precision | Macro Recall | Macro F1 | Focus F1 | Focus Confusion Rate | Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,423 | 0.8320 | 0.8260 | 0.7901 | 0.7839 | 0.5405 | 32.36% | 0.5999 |

검증 Macro F1 0.8398에서 Test 0.7839로 약 5.59%p 감소했습니다. 신체 특징 기반 Crop만으로 일반화 및 유사 운동 구분 문제가 해결되지 않았음을 시사합니다.

근거: [comparison.csv](02_mid/model/results_partial/comparison.csv), [all/val_metrics.csv](02_mid/model/results_partial/all/val_metrics.csv), [all/test/test_metrics.csv](02_mid/model/results_partial/all/test/test_metrics.csv).

## 8. 최종 단계 — YOLO 사람 검출 및 CSV 관절 기반 증강

### 8-1. 개선 방향

중간 실험에서는 관절 부분 Crop을 추가해도 유사 운동의 혼동이 충분히 해소되지 않았습니다. 최종 단계에서는 모델이 운동 수행자와 신체 주변 영역에 집중하도록 사람 영역을 먼저 검출하고, 대상 운동에 관절 기반 증강을 추가했습니다. 입력 해상도는 224에서 320으로 확대하고, 전체 ResNet18을 학습하도록 변경했습니다.

YOLO11n-pose는 사람 검출용 보조 모델이며, 실제 운동 종류 분류는 ResNet18이 수행합니다. 관절 Crop의 위치는 YOLO가 예측한 관절이 아니라 제공된 `keypoints.csv`의 좌표를 사용합니다.

### 8-2. 사람 영역 검출과 좌표 보정 (r1.2/r1.4)

1. Train 및 Validation의 RGB 원본 9,539장을 YOLO11n-pose에 입력합니다 (`imgsz=640`, 검출 batch=8, confidence threshold=0.7).
2. 검출된 박스가 여러 개이면 면적이 가장 큰 사람 박스를 선택합니다.
3. 박스 폭·높이 각각의 30% Margin을 네 방향에 추가하고 이미지 경계를 넘지 않도록 제한합니다.
4. 검출 실패 또는 유효하지 않은 박스는 원본 전체 영역으로 대체합니다. r1.2의 기록상 128장 미검출(약 1.34%)이며, 원본으로 대체하여 분류 데이터에서 제거하지 않습니다.
5. 대상 Train 이미지에서 유효한 허리·양손목·양무릎 좌표를 읽고 사람 Crop의 시작점을 차감합니다.
6. 각 관절 그룹의 최소/최대 좌표로 박스를 구한 뒤 Margin을 추가합니다. 그룹 관절이 모두 존재하고 사람 영역 내부에 있을 때만 추가합니다.
7. 사람 Crop과 관절 Crop을 320×320 Letterbox로 변환하여 분류기에 입력합니다.

좌표 변환은 다음과 같습니다.

```text
원본 좌표: (x, y)
사람 Crop의 좌상단: (x1, y1)
사람 Crop 내부 좌표: (x - x1, y - y1)

mx = max((max(xs) - min(xs)) × 0.3, 24)
my = max((max(ys) - min(ys)) × 0.3, 24)

Crop box = (min(xs)-mx, min(ys)-my, max(xs)+mx, max(ys)+my)
```

박스는 정수 좌표로 변환하고 사람 Crop 경계 안으로 제한합니다. `point_status == 'ok'`, `split == 'train'`, 좌표 범위 `0 ≤ x < 384`, `0 ≤ y < 216`을 만족하는 좌표만 사용합니다. 원본 이미지 규격이 다르거나 사람이 미검출된 경우 관절 Crop을 추가하지 않습니다.

| 영역 | 사용 관절명 | 목적 |
|---|---|---|
| Waist | `Waist` | 허리 주변과 몸통의 국소 특징 |
| Wrist | `Left Wrist`, `Right Wrist` | 손 위치 및 운동 기구와의 관계 |
| Knee | `Left Knee`, `Right Knee` | 하체 위치와 무릎 주변 특징 |

### 8-3. 최종 전처리 및 랜덤 증강

모든 입력은 종횡비를 유지한 채 가장 긴 변을 320px로 맞추고 중앙 배치하여 320×320으로 변환합니다. 보간 방식은 PIL Bilinear, Padding은 RGB `(124,116,104)`입니다. 이후 Tensor 변환과 ImageNet 정규화를 수행합니다.

| 변환 | 세부 설정 |
|---|---|
| 좌우 반전 | `RandomHorizontalFlip(p=0.5)` |
| Affine 이동 | `translate=(0.05, 0.05)` |
| Affine 스케일 | `scale=(0.9, 1.1)` |
| 회전 | `degrees=0` (회전 증강 없음) |
| 밝기/대비 | `ColorJitter(brightness=0.2, contrast=0.2)` |
| 입력 크기 | 320×320 Letterbox |
| 정규화 | ImageNet mean/std |

r1.2/r1.4에서는 세 대상 클래스의 Train 사람 Crop 및 추가 관절 Crop에 랜덤 증강을 적용하고 다른 클래스와 Val에는 기본 전처리만 적용합니다. r1.3은 대상 클래스의 허리·손목 Crop에만 랜덤 증강을 적용합니다.

### 8-4. 실험별 데이터 구성

| 비교 항목 | R1.2 | R1.3 | R1.4 |
|---|---|---|---|
| 기본 Train 입력 | 사람 Crop (실패 시 원본) | 원본 | 사람 Crop (실패 시 원본) |
| 원본을 별도 전부 추가 | 아니요 | 예 | 아니요 |
| 사람 Crop을 별도 추가 | 아니요 (기본 입력) | 예 (검출 성공만) | 아니요 (기본 입력) |
| 추가 관절 Crop | 허리, 손목, 무릎 | 허리, 손목 | 허리, 손목, 무릎 |
| 기본 Train 표본 | 8,113 | 8,113 | 8,113 |
| 추가 사람 Crop | 0 | 8,009 | 0 |
| 추가 관절 Crop | 5,664 | 3,776 | 5,664 |
| 전체 Train 표본 | **13,777** | **19,898** | **13,777** |
| Validation | 사람 Crop/실패 시 원본 | 원본만 | 사람 Crop/실패 시 원본 |
| Validation 표본 | 1,426 | 1,426 | 1,426 |
| 랜덤 증강 범위 | 대상 Train 전체 | 대상 관절 Crop만 | 대상 Train 전체 |

r1.3에서 원본과 사람 Crop을 함께 학습시키는 목적은 전신·배경 문맥과 인물 중심 정보를 함께 활용하는 것입니다. 다만 Val은 원본만 사용하기 때문에 r1.2/r1.4와 평가 입력 형태가 다릅니다. 추가 표본 수가 많다고 반드시 검증 성능이 개선되는 것은 아닙니다.

### 8-5. 모델 및 하이퍼파라미터

```python
model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, 12)
)
```

| 항목 | 최종 단계 설정 |
|---|---|
| 분류 모델 | ResNet18 Full Fine-tuning (모든 레이어 학습) |
| 초기 가중치 | ImageNet `ResNet18_Weights.DEFAULT` |
| 분류 Head | Dropout(0.3) + Linear(512, 12) |
| 총 학습 가능 파라미터 | 11,182,668 (표준 구조 기준, Dropout 파라미터 없음) |
| Batch Size | 32 |
| Seed | 42 |
| Optimizer | AdamW |
| Backbone LR | 1e-4 |
| Head LR | 1e-3 |
| Weight Decay | 1e-4 |
| Scheduler | CosineAnnealingLR, `T_max=EPOCHS` |
| Loss | CrossEntropyLoss |
| 혼합 정밀도 | CUDA 사용 시 AMP/GradScaler 활성화 |
| 저장 기준 | Validation Macro F1 최대 Epoch의 state_dict |
| Early Stopping | 별도 적용하지 않음 |

분류 Head에는 새 가중치가 초기화되므로 Backbone보다 10배 큰 학습률을 적용하고, CosineAnnealingLR을 통해 학습률을 조절합니다. Dropout과 Weight Decay는 과적합 완화를 고려한 설정이지만, 각 구성 요소의 단독 효과는 별도의 통제 실험으로 입증되지 않았습니다.

**Epoch 기록 주의:** 현재 r1.2 코드 셀의 `EPOCHS` 값은 50이지만 저장된 학습 로그는 `30/30`까지입니다. r1.3과 r1.4는 `50/50`까지 실행된 기록이 있습니다. 아래 비교에서는 저장된 실행 로그의 실제 Epoch 수를 사용하며, r1.2를 재실행할 때 저장 결과를 재현하려면 30 Epoch 설정을 우선 확인해야 합니다. r1.4는 파일명에 tuning이 있지만 현재 코드상 r1.2와 주요 하이퍼파라미터가 동일하여, 30→50 Epoch 실행 차이 외의 변경 효과는 확인되지 않습니다.

## 9. 최종 실험 결과 및 모델 선정

### 9-1. Validation 성능 비교

| 실험 | 실제 실행 Epoch | Best Epoch | Train Macro F1 (no random aug) | Val Macro F1 | Val Accuracy | Train–Val F1 Gap |
|---|---:|---:|---:|---:|---:|---:|
| **R1.2** | 30 | 23 | 0.9997 | **0.9350** | **94.39%** | **6.47%p** |
| R1.3 | 50 | 10 | 0.9983 | 0.9126 | 92.71% | 8.57%p |
| R1.4 | 50 | 36 | 1.0000 | 0.9327 | 94.18% | 6.73%p |

Train Macro F1은 최고 검증 체크포인트를 불러온 뒤 랜덤 증강을 제거하여 Train 표본(추가 Crop 포함)을 재평가한 결과입니다. 따라서 Gap은 학습 중의 랜덤 증강 Train F1과 Validation F1을 직접 차감한 값과 다를 수 있습니다.

### 9-2. 최종 후보 R1.2 선정 이유

- 최종 단계의 세 실험 중 가장 높은 검증 Macro F1과 Accuracy를 기록했습니다.
- R1.3보다 검증 Macro F1이 약 2.24%p 높고, Train 표본 수는 더 적습니다. 다만 평가 전처리 및 증강 종류가 다르므로 원본 추가 자체의 악영향을 단정할 수 없습니다.
- R1.4보다 검증 Macro F1이 약 0.23%p 높았으며, 저장된 실행 기록상 더 적은 Epoch를 학습했습니다. 동일 GPU 시간 측정값이 없어 실제 학습 시간 절감 폭은 확인되지 않습니다.
- R1.2의 Train–Val Gap은 세 실험 중 가장 작지만 약 6.47%p의 차이가 남아 있어 과적합이 해결되었다고 볼 수 없습니다.

따라서 이 README에서는 R1.2를 **검증 성능 기준 우선 최종 후보**로 정리합니다. 실제 독립 Test 평가 및 최종 가중치 파일은 추가 확인이 필요합니다.

### 9-3. R1.2 클래스별 Validation 성능

| ID | 클래스 | Precision | Recall | F1 | Support |
|---:|---|---:|---:|---:|---:|
| 0 | Y - Exercise | 0.97 | 1.00 | 0.98 | 62 |
| 1 | 니푸쉬업 | 1.00 | 1.00 | 1.00 | 160 |
| 2 | 덤벨 벤트오버 로우 | 0.96 | 0.92 | 0.94 | 152 |
| 3 | 딥스 | 1.00 | 1.00 | 1.00 | 128 |
| 4 | 라잉 레그 레이즈 | 0.99 | 0.93 | 0.96 | 128 |
| 5 | 랫풀 다운 | 1.00 | 0.98 | 0.99 | 128 |
| 6 | 로잉머신 | 1.00 | 1.00 | 1.00 | 160 |
| 7 | 바벨 데드리프트 | 0.90 | 0.78 | 0.83 | 158 |
| 8 | 바벨 런지 | 0.90 | 0.98 | 0.94 | 160 |
| 9 | 바벨 로우 | 0.58 | 0.71 | 0.64 | 62 |
| 10 | 바이시클 크런치 | 0.90 | 0.98 | 0.94 | 64 |
| 11 | 케이블 크런치 | 0.98 | 1.00 | 0.99 | 64 |

클래스별 수치는 Notebook에 표시된 소수점 둘째 자리 결과입니다. 니푸쉬업, 딥스, 로잉머신은 해당 검증 데이터에서 F1 1.00을 기록했으나 실제 운영 환경에서도 동일한 성능을 보장하는 것은 아닙니다.

### 9-4. 핵심 혼동 클래스 성능 비교

| 운동 | 초기 오류 분석 F1 | R1.2 F1 | R1.3 F1 | R1.4 F1 |
|---|---:|---:|---:|---:|
| 덤벨 벤트오버 로우 | 0.6522 | 0.94 | 0.83 | **0.95** |
| 바벨 데드리프트 | 0.7329 | **0.83** | 0.81 | 0.80 |
| 바벨 로우 | 0.3799 | **0.64** | 0.50 | 0.60 |

초기 오류 분석과 최종 단계의 데이터셋 및 추론 조건이 달라 엄밀한 개선량으로 해석할 수 없지만, 기록된 결과상 세 클래스의 F1이 높아진 경향을 확인할 수 있습니다. 특히 바벨 로우는 R1.2에서도 Precision 0.58, F1 0.64로 가장 낮아 후속 오류 분석이 필요합니다. R1.4는 덤벨 벤트오버 로우에서 더 좋은 F1을 보이지만 나머지 두 대상 클래스와 전체 검증 Macro F1은 R1.2가 더 높았습니다.

### 9-5. 학습 곡선 및 혼동행렬

#### R1.2 Learning Curves

![R1.2 Learning Curves](readme_assets/r12_learning_curves.png)

#### R1.2 Validation Confusion Matrix

![R1.2 Confusion Matrix](readme_assets/r12_confusion_matrix.png)

#### R1.3 / R1.4 Learning Curves

![R1.3 Learning Curves](readme_assets/r13_learning_curves.png)

![R1.4 Learning Curves](readme_assets/r14_learning_curves.png)

그래프는 새 학습을 실행하여 생성한 것이 아니라 기존 Notebook의 저장된 출력에서 추출했습니다.

### 9-6. 단계별 실험 요약

| 단계 | 대표 조건 | Validation Macro F1 | Test Macro F1 | 주요 판단 |
|---|---|---:|---:|---|
| 초기 | Scratch | 0.7821 | 0.7389 | 무작위 초기화 성능 확인 |
| 초기 | Feature Extraction | 0.7241 | 0.6424 | 고정 특징만으로 학습하는 조건 비교 |
| 초기 | Partial | 0.8827 | 0.8800 | 성능 및 학습 효율 검토 |
| 초기 | Full | 0.9033 | 0.8712 | 초기 검증 기준 최적 |
| 오류 분석 | 별도 320 Letterbox 추론 | 0.8548 | — | 3개 운동에 오류 집중 확인 |
| 중간 | All Crop Partial | 0.8398 | 0.7839 | 중간 전체 검증 기준 최적 |
| 최종 | R1.2 | **0.9350** | — | 최종 검증 기준 우선 후보 |
| 최종 | R1.3 | 0.9126 | — | 원본+사람+국소 영역 조합 검토 |
| 최종 | R1.4 | 0.9327 | — | 장기 학습 결과 비교 |

`—`는 해당 기록에서 확인되지 않거나 실시하지 않은 평가를 나타냅니다. 초기/중간/최종은 데이터 구성, 모델 학습 범위 및 평가 입력이 달라 통제된 동일 조건 비교가 아닙니다. 특히 중간 All의 Test Macro F1 0.7839를 R1.2의 Test 성능으로 사용하면 안 됩니다.

## 10. 활용 방향 및 추론 설계 (후속 제안)

현재 압축본은 모델 학습 및 평가 Notebook 중심입니다. Streamlit 앱이나 OpenAI VLM 실행 기록은 포함되지 않았으므로 아래는 완료된 구현이 아니라 모델을 활용할 때의 후속 설계입니다.

### 10-1. 이미지 기반 운동 분류 데모

```mermaid
flowchart LR
    A[사용자 RGB 이미지 업로드] --> B[YOLO 사람 검출]
    B --> C[Margin 30% 사람 Crop 또는 원본]
    C --> D[320 Letterbox + Normalize]
    D --> E[ResNet18 best.pt]
    E --> F[Softmax 12개 클래스]
    F --> G[예측 운동명 + Top 3 + Confidence]
```

Streamlit 데모는 이미지 업로드, 검출 박스/전처리 이미지 미리보기, 운동 종류 예측, Top-3 후보 확률, 낮은 확신의 재촬영 안내 등을 제공할 수 있습니다. 실제 배포 전에 최종 모델 체크포인트를 확보하고 추론에서 동일한 전처리와 클래스 매핑을 적용해야 합니다. Softmax 점수는 보정된 신뢰도나 자세 정확성의 확률로 간주하지 않습니다.

### 10-2. VLM 활용 계획

오분류 이미지의 사람 영역, 운동 기구, 관절 위치, 카메라 관점을 VLM으로 설명하게 하고 실제 이미지 및 정답 라벨과 대조하여 오류 개선 가설을 도출할 수 있습니다. 향후 분석 시 모델 ID, 프롬프트, 이미지 ID, 응답 원문, 표본 선정 기준과 수정 실험 결과를 함께 기록해야 합니다.

현재 자료에서는 VLM 호출 및 원문 응답이 확인되지 않았습니다. Grad-CAM과 Confusion Matrix 기반 오류 분석은 수행되었지만, 이를 VLM 실험 수행 결과로 서술하지 않습니다.

## 11. 한계 및 배운 점

### 11-1. 프로젝트의 한계

1. **단일 이미지의 시간 정보 부족:** 운동은 연속 움직임입니다. 로우와 데드리프트처럼 순간 자세가 유사한 경우 영상의 동작 방향이나 변화량 없이 구분하기 어려울 수 있습니다.
2. **클래스 불균형과 유사 클래스 혼동:** 바벨 로우는 재구성 Train에서 306장으로 상대적으로 적고 최종 검증 F1도 0.64로 낮습니다. 표본 수, 운동 기구, 동작 단계, 촬영 각도의 영향을 분리한 추가 분석이 필요합니다.
3. **과적합:** 최종 세 실험 모두 Train Macro F1은 거의 1.0인 반면 Val F1은 0.91~0.94입니다. Crop은 동일 원본에서 파생되므로 표본 수 증가가 독립적 정보 증가를 의미하지 않습니다.
4. **사람 검출 및 좌표 오차:** 검출 실패, 잘못된 인물 선택, 운동 기구가 잘리는 문제, 리사이즈 추정 좌표 및 EXIF 불일치 가능성이 있습니다. 사람/관절 영역 시각화 검토가 필요합니다.
5. **평가 조건 차이:** 초기/중간/최종의 데이터셋, 해상도, 학습 전략이 서로 다르고 R1.3과 R1.2의 Val 입력도 다릅니다. 정확한 구성 요소별 기여도를 산출하기 어렵습니다.
6. **최종 Test 미실시 및 제한된 재현성:** 최종 단계는 Val을 이용한 비교만 기록되어 있으며 독립 Test 성능, 최종 가중치, 정확한 환경 버전, 실제 운영 데이터 결과는 확인되지 않습니다. 단일 Seed에 의존한 결과입니다.
7. **모델 도메인 차이:** ImageNet 사전학습은 일반 물체 이미지 기반이므로 신체 움직임과 운동 기구의 관계를 최적으로 표현한다고 보장할 수 없습니다.

### 11-2. 배운 점

- 전이학습은 이번 초기 실험에서 Scratch보다 높은 검증 성능을 제공했지만, 동결 범위와 전처리 선택에 따라 결과가 달라졌습니다.
- Accuracy와 전체 평균만으로는 특정 운동의 낮은 성능을 확인하기 어렵기 때문에 Macro F1, 클래스별 Precision/Recall, 방향별 Confusion Matrix가 필요합니다.
- 오류 분석에서 찾은 가설은 곧바로 정답으로 채택하는 것이 아니라 실제 데이터 증강 및 학습 비교로 검토해야 합니다.
- 원본을 많이 복제하거나 Epoch를 늘리는 것만으로 일반화 성능이 개선되는 것은 아닙니다. 증강의 정보 보존, 평가 전처리의 일관성, 클래스별 혼동 변화를 함께 살펴야 합니다.
- Grad-CAM과 Softmax Confidence는 보조 분석 지표이며 모델의 인과적인 판단 이유를 보장하지 않습니다.
- 최종 모델은 학습 성능이 아니라 검증 성능을 기준으로 선택하고, 이후 독립 Test를 통해 일반화 성능을 평가해야 합니다.

### 11-3. 후속 개선 계획

| 우선순위 | 개선 방향 | 검증 방법 |
|---|---|---|
| 1 | R1.2 최종 체크포인트 확보 및 독립 Test | 동일한 사람 Crop/320 Letterbox로 Test 1회 평가 |
| 2 | 동일 조건 Ablation Study | 원본만, YOLO 사람 Crop만, 사람+관절 Crop, 랜덤 증강 on/off 비교 |
| 3 | 과적합 완화 | Early Stopping, Weight Decay/Dropout, 학습률 및 증강 강도 비교 |
| 4 | 바벨 로우 집중 개선 | 오분류 방향·관점·운동 기구별 오류율, 클래스 가중치/샘플링 비교 |
| 5 | 추론 일관성 확보 | Train/Val/Test에서 동일한 기본 전처리, 탐지 실패 시 fallback 검증 |
| 6 | 반복 실험 | 여러 Seed 또는 수행자 기준 그룹 검증, 평균 및 표준편차 기록 |
| 7 | 도메인 맞춤 사전학습 모델 | ResNet18 기준을 유지하며 인체 자세·행동 인식 사전학습 모델과 비교 |
| 8 | 영상/관절 정보 확장 | 별도 후속 과제로 시계열 모델이나 RGB-관절 특징 결합 분류 검토 |
| 9 | 서비스 데모 및 VLM 분석 | Streamlit 추론 데모, VLM 오류 가설 검증, 실제 입력 일반화 평가 |

## 12. 실험 근거 및 재현성 체크리스트

| 자료 | 확인 가능한 내용 |
|---|---|
| `01_pre/data_preprocessing/02_data_EDA.ipynb` | 초기 클래스별 데이터 분포 |
| `01_pre/data_preprocessing/01_re_data_load.ipynb` | 재구성 데이터 수 및 파일 연결 결과 |
| `01_pre/model/*.ipynb` | 4개 학습 전략, 48개 조건의 Validation/Test F1 및 학습 시간 |
| `01_pre/data_preprocessing/error_analysis_basic.ipynb` | Validation 오류 198건, 혼동 조합, Confidence, Grad-CAM |
| `02_mid/model/results_partial/comparison.csv` | 세 Crop 조합의 Validation 비교 |
| `02_mid/model/results_partial/*/config.json` | 실제 중간 실험 설정 |
| `02_mid/model/results_partial/all/test/test_metrics.csv` | 중간 All 모델의 독립 Test 결과 |
| `03_final/r1.2_yolo_pose_3class.ipynb` | 검증 최고 F1 0.934981, Accuracy 0.943899 |
| `03_final/r1.3_original_person_waist_wrist.ipynb` | 원본·사람·허리·손목 조합 비교 |
| `03_final/r1.4_yolo_pose_3class_tuning.ipynb` | 50 Epoch 학습 기록 및 검증 결과 |

- [x] 데이터셋별 클래스 구성 및 실제 로더 표본 수 기록
- [x] 초기 4개 학습 전략과 전처리/증강 48개 조건 비교
- [x] 오류 집중 클래스 및 대표 혼동 방향 기록
- [x] 중간 Crop 실험의 설정·가중치·Val/Test 결과 확인
- [x] 최종 단계 저장된 학습 로그와 검증 평가 결과 비교
- [ ] 원본 이미지/메타데이터와 최종 체크포인트 확보
- [ ] 최종 모델 독립 Test 및 외부 데이터 검증
- [ ] 패키지 버전 및 환경 잠금 파일 정리
- [ ] 최종 단계 동일 조건 Ablation 및 다중 Seed 반복 실험
- [ ] Streamlit/VLM 코드 및 실행 근거 정리

---

## 결론

본 프로젝트는 12개 피트니스 운동 이미지 분류를 위해 ResNet18의 Scratch 및 ImageNet 전이학습을 비교하고, 오분류가 집중된 유사 운동 3종에 관절 기반 증강을 적용했습니다. Keypoint R-CNN 기반 Crop 비교를 거쳐 YOLO 사람 검출과 제공 관절 좌표를 활용한 선택적 증강, 320×320 Letterbox, Full Fine-tuning으로 실험을 확장했습니다.

저장된 최종 단계 실험에서 R1.2가 Validation Macro F1 **0.9350**, Accuracy **94.39%**를 기록하여 우선 후보로 선정되었습니다. 다만 과적합, 바벨 로우 혼동, 실험 조건 차이, 최종 Test 미실시가 남아 있으므로 독립 평가 및 재현성 확보가 다음 단계의 핵심 과제입니다.
