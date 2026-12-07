"""Validation Macro F1 개선 여부를 기반으로 학습 중단 판단."""
import math


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        if patience < 1 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError('patience는 1 이상, min_delta는 0 이상의 유한수여야 합니다.')
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0

    def __call__(self, score):
        """True이면 중단. 체크포인트 저장은 train.py에서 독립적으로 수행."""
        if not math.isfinite(score):
            raise ValueError('Validation Macro F1이 유한수가 아닙니다.')
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience
