import torch
from pathlib import Path

device = torch.device('cuda')
dtype = torch.float32

# Project root = one level above this file (src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT   = PROJECT_ROOT / "data"
RESULT_ROOT = PROJECT_ROOT / "result"
