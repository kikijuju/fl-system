# ckpt.py - 체크포인트 포맷(공용)
import torch
from pathlib import Path

def save_ckpt(path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(kwargs, path)

def load_ckpt(path):
    return torch.load(path, map_location="cpu")

def exists(path):
    return Path(path).exists()
