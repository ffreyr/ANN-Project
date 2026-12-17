"""Final değerlendirme: kayıtlı checkpoint'leri test setinde ölçer.

Örnek: python -m src.evaluate
Yalnızca tüm deneyler bitince çalıştırın; test sonucuna bakıp ayar değiştirilmez.
"""

import matplotlib

matplotlib.use("Agg")  # ekran gerektirmeden dosyaya çizer

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.data import NUM_CLASSES, build_loaders, load_splits
from src.train import build_model, compute_metrics, predict
from src.utils import (
    CHECKPOINT_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    get_device,
    load_checkpoint,
)

TOP_PAIRS = 10
FIGURE_DPI = 300  # docs/REPORT_PLAN.md


def evaluate_checkpoint(checkpoint: dict) -> tuple[dict, np.ndarray]:
    """Return the test result row and the confusion matrix of one run."""
    info = checkpoint["info"]
    device = get_device()
    # Aynı seed ve shots ile eğitimdeki sözlük / TF-IDF birebir yeniden kurulur.
    _, test_loader, input_size = build_loaders(
        info["config"], info["shots"], info["seed"], eval_split="test"
    )
    model = build_model(info["model"], info["config"], input_size)
    model.load_state_dict(checkpoint["state_dict"])
    labels, predictions, _ = predict(model.to(device), test_loader, device)

    row = {
        "model": info["model"],
        "shots": "full" if info["shots"] is None else str(info["shots"]),
        "seed": info["seed"],
        **compute_metrics(labels, predictions),
        "params": info["params"],
        "train_time_s": info["train_time_s"],
    }
    return row, confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds for each model and data size."""
    return (
        results.groupby(["model", "shots"])
        .agg(
            seeds=("seed", "count"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            params_mean=("params", "mean"),
            train_time_s_mean=("train_time_s", "mean"),
        )
        .round(4)
        .reset_index()
    )


def most_confused_pairs(matrix: np.ndarray, names: list[str]) -> pd.DataFrame:
    """List the intent pairs mixed up most often, counting both directions."""
    errors = matrix + matrix.T  # A->B ve B->A aynı çift sayılır
    # Yalnızca köşegenin üstü: doğru tahminler ve tekrar eden çiftler dışarıda.
    rows, cols = np.triu_indices(len(names), k=1)
    order = np.argsort(-errors[rows, cols], kind="stable")[:TOP_PAIRS]
    return pd.DataFrame(
        {
            "intent_a": [names[rows[i]] for i in order],
            "intent_b": [names[cols[i]] for i in order],
            "a_predicted_as_b": [matrix[rows[i], cols[i]] for i in order],
            "b_predicted_as_a": [matrix[cols[i], rows[i]] for i in order],
        }
    )


def plot_confusion_matrix(matrix: np.ndarray, names: list[str], title: str, path) -> None:
    """Draw the row-normalized confusion matrix."""
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        shares,
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "Gerçek niyet içindeki oran"},
        ax=ax,
    )
    ax.tick_params(labelsize=6)
    ax.set(title=title, xlabel="Tahmin edilen niyet", ylabel="Gerçek niyet")
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(history: list[dict], title: str, path) -> None:
    """Draw training and validation loss per epoch."""
    table = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(table["epoch"], table["train_loss"], marker="o", label="Eğitim")
    ax.plot(table["epoch"], table["val_loss"], marker="s", label="Doğrulama")
    ax.set(title=title, xlabel="Epoch", ylabel="Kayıp")
    ax.legend()
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Evaluate every checkpoint and write all tables and figures."""
    paths = sorted(CHECKPOINT_DIR.glob("*.pt"))
    if not paths:
        raise SystemExit("checkpoints/ boş. Önce python -m src.train çalıştırın.")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows, matrices = [], {}
    for path in paths:
        checkpoint = load_checkpoint(path)
        row, matrix = evaluate_checkpoint(checkpoint)
        rows.append(row)
        print(f"{path.stem}: acc {row['accuracy']:.4f} | F1 {row['macro_f1']:.4f}")
        # Aynı deneyin seed'leri toplanır; tek bir seed'in şansına bakılmaz.
        key = f"{row['model']}_{row['shots']}"
        matrices[key] = matrices.get(key, 0) + matrix
        plot_loss_curves(
            checkpoint["info"]["history"], path.stem, FIGURES_DIR / f"loss_{path.stem}.png"
        )

    results = pd.DataFrame(rows)
    results.round(4).to_csv(TABLES_DIR / "test_results.csv", index=False)
    summary = summarize(results)
    summary.to_csv(TABLES_DIR / "summary.csv", index=False)
    print(summary.to_string(index=False))

    _, names = load_splits()
    for key, matrix in matrices.items():
        most_confused_pairs(matrix, names).to_csv(
            TABLES_DIR / f"confused_pairs_{key}.csv", index=False
        )
        plot_confusion_matrix(
            matrix, names, f"Karışıklık matrisi: {key}", FIGURES_DIR / f"confusion_{key}.png"
        )


if __name__ == "__main__":
    main()
