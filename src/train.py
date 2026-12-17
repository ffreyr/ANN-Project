"""Tüm modeller için tek eğitim döngüsü.

Örnek: python -m src.train --model bert --seed 42 --shots 10
"""

import argparse
import copy
import time

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.data import NUM_CLASSES, build_loaders
from src.utils import (
    CHECKPOINT_DIR,
    TABLES_DIR,
    append_csv_row,
    count_parameters,
    get_device,
    make_run_name,
    save_checkpoint,
    set_seed,
)

# Varsayılanlar docs/MODELS.md ile aynıdır; birini değiştirince diğerini de güncelle.
BILSTM_CONFIG = {
    "input_kind": "words",
    "min_freq": 2,
    "max_len": 64,
    "embed_dim": 300,
    "hidden_dim": 128,
    "dropout": 0.3,
    "lr": 1e-3,
    "batch_size": 64,
    "epochs": 30,
    "few_shot_epochs": 30,
    "patience": 5,
    "warmup_ratio": None,
}
CONFIGS = {
    "mlp": {
        "input_kind": "tfidf",
        "max_features": 20_000,
        "hidden_dims": [512, 256],
        "dropout": 0.3,
        "lr": 1e-3,
        "batch_size": 64,
        "epochs": 30,
        "few_shot_epochs": 30,
        "patience": 5,
        "warmup_ratio": None,
    },
    "bilstm": {**BILSTM_CONFIG, "pooling": "max"},
    "bilstm_attn": {**BILSTM_CONFIG, "pooling": "attention"},
    "bert": {
        "input_kind": "wordpiece",
        "pretrained_name": "bert-base-uncased",
        "max_len": 64,
        "dropout": 0.1,
        "lr": 2e-5,
        "batch_size": 32,
        "epochs": 4,
        "few_shot_epochs": 15,
        "patience": None,  # epoch sayısı az; yalnızca en iyi epoch seçilir
        "warmup_ratio": 0.1,
    },
}


def build_model(model_name: str, config: dict, input_size: int) -> nn.Module:
    """Create the requested model; every model maps a batch to [B, 77] logits."""
    # Importlar burada: bir modelin dosyası henüz yokken diğerleri çalışabilsin.
    if model_name == "mlp":
        from src.models.mlp import MLP

        return MLP(input_size, config["hidden_dims"], NUM_CLASSES, config["dropout"])
    if model_name in ("bilstm", "bilstm_attn"):
        from src.models.bilstm import BiLSTMClassifier

        return BiLSTMClassifier(
            vocab_size=input_size,
            embed_dim=config["embed_dim"],
            hidden_dim=config["hidden_dim"],
            num_classes=NUM_CLASSES,
            dropout=config["dropout"],
            pooling=config["pooling"],
        )
    if model_name == "bert":
        from src.models.bert_clf import BertClassifier

        return BertClassifier(config["pretrained_name"], NUM_CLASSES, config["dropout"])
    raise ValueError(f"Bilinmeyen model: {model_name}")


def move_to_device(batch: dict, device: torch.device) -> dict:
    """Move every tensor of a batch to the device."""
    return {name: tensor.to(device) for name, tensor in batch.items()}


def build_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float | None
) -> LambdaLR:
    """Linear warmup then linear decay; constant learning rate if no warmup."""

    def lr_factor(step: int) -> float:
        # Dönen değer config'teki öğrenme oranıyla çarpılır.
        if warmup_ratio is None:
            return 1.0
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / (total_steps - warmup_steps))

    return LambdaLR(optimizer, lr_factor)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    device: torch.device,
) -> float:
    """Update the weights on every training batch; return the mean loss."""
    model.train()  # dropout açık
    total_loss = 0.0
    for batch in loader:
        batch = move_to_device(batch, device)
        loss = nn.functional.cross_entropy(model(batch), batch["labels"])
        optimizer.zero_grad()  # PyTorch gradyanları biriktirir; eskileri silinmeli
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(batch["labels"])
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[int], float]:
    """Return true labels, predicted labels and the mean loss."""
    model.eval()  # dropout kapalı
    labels, predictions, total_loss = [], [], 0.0
    for batch in loader:
        batch = move_to_device(batch, device)
        logits = model(batch)
        loss = nn.functional.cross_entropy(logits, batch["labels"], reduction="sum")
        total_loss += loss.item()
        labels += batch["labels"].tolist()
        predictions += logits.argmax(dim=1).tolist()
    return labels, predictions, total_loss / len(labels)


def compute_metrics(labels: list[int], predictions: list[int]) -> dict[str, float]:
    """Accuracy, and macro F1 which weights all intents equally."""
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    epochs: int,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    """Train and return the best epoch's validation metrics and the history.

    The model holds the weights of the best epoch when this returns.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    total_steps = epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps, config["warmup_ratio"])

    best, best_state, history = None, None, []
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        labels, predictions, val_loss = predict(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **compute_metrics(labels, predictions),
        }
        history.append(row)
        print(
            f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"
            f" | val acc {row['accuracy']:.4f} | val F1 {row['macro_f1']:.4f}",
            flush=True,
        )

        if best is None or row["macro_f1"] > best["macro_f1"]:
            best = row
            # Kopya şart: state_dict ağırlıkların kendisini gösterir ve sonraki
            # epoch'ta üzerine yazılırdı.
            best_state = copy.deepcopy(model.state_dict())
        elif config["patience"] and epoch - best["epoch"] >= config["patience"]:
            print(f"Early stopping: {config['patience']} epoch boyunca artış yok.")
            break

    model.load_state_dict(best_state)
    return best, history


def run_training(model_name: str, config: dict, shots: int | None, seed: int) -> None:
    """Run one experiment and save its checkpoint and its runs.csv row."""
    set_seed(seed)
    device = get_device()
    run_name = make_run_name(model_name, shots, seed)
    train_loader, val_loader, input_size = build_loaders(
        config, shots, seed, eval_split="val"
    )
    model = build_model(model_name, config, input_size).to(device)
    params = count_parameters(model)
    print(f"{run_name} | {device} | {len(train_loader.dataset)} örnek | {params:,} par.")

    epochs = config["epochs"] if shots is None else config["few_shot_epochs"]
    start = time.perf_counter()
    best, history = fit(model, train_loader, val_loader, config, epochs, device)
    train_time = time.perf_counter() - start

    info = {
        "model": model_name,
        "shots": shots,
        "seed": seed,
        "config": config,
        "params": params,
        "train_time_s": train_time,
        "best_epoch": best["epoch"],
        "history": history,
    }
    save_checkpoint(CHECKPOINT_DIR / f"{run_name}.pt", model, info)
    # Buradaki skorlar DOĞRULAMA skorudur; test skorlarını evaluate.py yazar.
    append_csv_row(
        TABLES_DIR / "runs.csv",
        {
            "model": model_name,
            "shots": "full" if shots is None else shots,
            "seed": seed,
            "accuracy": round(best["accuracy"], 4),
            "macro_f1": round(best["macro_f1"], 4),
            "params": params,
            "train_time_s": round(train_time, 1),
        },
    )
    print(f"En iyi epoch {best['epoch']} | val F1 {best['macro_f1']:.4f}")


def parse_args() -> argparse.Namespace:
    """Read the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(CONFIGS), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shots", type=int, choices=[10, 30], default=None)
    parser.add_argument("--epochs", type=int, help="varsayılan epoch sayısını ezer")
    parser.add_argument("--batch-size", type=int, help="bellek yetmezse küçült")
    parser.add_argument("--lr", type=float, help="öğrenme oranını ezer")
    return parser.parse_args()


def main() -> None:
    """Merge the defaults with the command line arguments and train."""
    args = parse_args()
    config = dict(CONFIGS[args.model])
    if args.epochs is not None:
        config["epochs"] = config["few_shot_epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.lr is not None:
        config["lr"] = args.lr
    run_training(args.model, config, args.shots, args.seed)


if __name__ == "__main__":
    main()
