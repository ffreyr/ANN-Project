"""Ortak yardımcılar: seed, cihaz seçimi, checkpoint ve sonuç kaydı."""

import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def set_seed(seed: int) -> None:
    """Fix every random number generator the project uses."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CUDA ve MPS üreteçlerini de ayarlar
    # cudnn varsayılan olarak en hızlı algoritmayı dener; bu seçim çalıştırmadan
    # çalıştırmaya değişip sonucu oynatabilir.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA (Colab) if available, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_run_name(model_name: str, shots: int | None, seed: int) -> str:
    """Build a unique name for a run, e.g. 'bert_10shot_seed42'."""
    data_part = "full" if shots is None else f"{shots}shot"
    return f"{model_name}_{data_part}_seed{seed}"


def save_checkpoint(path: Path, model: nn.Module, info: dict) -> None:
    """Save model weights together with the run info needed to rebuild it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "info": info}, path)


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint on CPU so a GPU-trained file also opens without a GPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def append_csv_row(path: Path, row: dict) -> None:
    """Append one row to a CSV file and write the header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
