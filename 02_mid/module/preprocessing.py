"""공통 Resize/Padding 및 3가지 관절 Crop 방식."""
from PIL import Image
import numpy as np

SIZE = 224
FOCUS_IDS = (2, 7, 9)
# 관절 인덱스는 COCO 17 keypoints의 0-based 번호.
CROP_SPECS = {
    'combined': (tuple(range(5, 17)), 0.25),
    'torso': ((5, 6, 11, 12), 0.2),
    'wrist': ((9, 10), 0.5),
    'knee': ((13, 14), 0.5),
}
PART_NAMES = tuple(CROP_SPECS)
CROP_SCHEMA = 'resize-first-v2-torso-wrist-knee'
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def resize_padding(image, size=SIZE):
    """모든 이미지에 공통 적용: 비율 유지, 가운데 배치, ImageNet 평균색 여백."""
    image = image.convert('RGB')
    w, h = image.size
    scale = size / max(w, h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new('RGB', (size, size), (124, 116, 104))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR),
                 ((size - w) // 2, (size - h) // 2))
    return canvas


def build_transform():
    """Resize/Padding 이후 Tensor 변환 및 ImageNet 정규화."""
    from torchvision import transforms as T
    return T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def crop_box(points, image_size, margin=0.25):
    """관절을 포함하는 최소 32px 사각형과 여백을 계산."""
    points = np.asarray(points, dtype=float)
    w, h = image_size
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError('관절 좌표 형식 오류')
    if not np.isfinite(points).all() or (points < 0).any() or (points[:, 0] >= w).any() or (points[:, 1] >= h).any():
        raise ValueError('유효하지 않은 관절 좌표')
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    cw = min(w, max(32, int(np.ceil((x2-x1+1)*(1+2*margin)))))
    ch = min(h, max(32, int(np.ceil((y2-y1+1)*(1+2*margin)))))
    left = max(0, min(int(np.floor((x1+x2-cw)/2)), w-cw))
    top = max(0, min(int(np.floor((y1+y2-ch)/2)), h-ch))
    return (left, top, left+cw, top+ch)


def joint_boxes(image, keypoints):
    """224×224 Resize/Padding 이미지 기준의 COCO 관절 좌표로 4개 영역 계산."""
    if image.size != (SIZE, SIZE):
        raise ValueError('먼저 resize_padding을 적용하세요.')
    points = np.asarray(keypoints, dtype=float)
    if points.ndim != 2 or points.shape[0] != 17 or points.shape[1] < 2:
        raise ValueError('COCO 관절 17개 필요')
    points = points[:, :2]
    return {
        part: crop_box(points[list(indices)], image.size, margin=margin)
        for part, (indices, margin) in CROP_SPECS.items()
    }


def crop_region(image, points, margin=0.25):
    return resize_padding(image.crop(crop_box(points, image.size, margin)))


def crops_from_boxes(image, boxes, parts=PART_NAMES):
    if image.size != (SIZE, SIZE):
        raise ValueError('Crop 좌표는 224×224 기준입니다.')
    result = {}
    for part in parts:
        box = boxes[part]
        if len(box) != 4 or not all(isinstance(v, (int, np.integer)) for v in box):
            raise ValueError('Crop box 형식 오류')
        x1,y1,x2,y2 = box
        if not (0 <= x1 < x2 <= SIZE and 0 <= y1 < y2 <= SIZE):
            raise ValueError('Crop box 범위 오류')
        result[part] = resize_padding(image.crop(box))
    return result


def combined_crop(image, keypoints):
    return crops_from_boxes(image, joint_boxes(image, keypoints), ('combined',))


def individual_crop(image, keypoints):
    return crops_from_boxes(image, joint_boxes(image, keypoints), PART_NAMES[1:])


def all_crop(image, keypoints):
    return crops_from_boxes(image, joint_boxes(image, keypoints))
