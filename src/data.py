"""BANKING77: yükleme, bölme, az veri alt kümeleri ve modele göre girdi hazırlama.

Batch sözlükleri:
  MLP          -> features [B, F], labels [B]
  BiLSTM, BERT -> input_ids [B, T], attention_mask [B, T], labels [B]
"""

import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from src.utils import DATA_DIR

DATASET_NAME = "PolyAI/banking77"
NUM_CLASSES = 77
VAL_RATIO = 0.10
# Bölme seed'i deney seed'inden ayrıdır: her deney aynı doğrulama setini görmeli.
SPLIT_SEED = 42

PAD_ID = 0  # BERT sözlüğünde de [PAD] = 0, bu yüzden iki model aynı collate'i kullanır
UNK_ID = 1


# --- Yükleme ve bölme ---


def load_splits() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return the train/val/test tables and the list of intent names."""
    raw = load_dataset(DATASET_NAME, cache_dir=str(DATA_DIR))
    label_names = raw["train"].features["label"].names
    official_train = raw["train"].to_pandas()
    train, val = train_test_split(
        official_train,
        test_size=VAL_RATIO,
        stratify=official_train["label"],
        random_state=SPLIT_SEED,
    )
    splits = {"train": train, "val": val, "test": raw["test"].to_pandas()}
    return {name: df.reset_index(drop=True) for name, df in splits.items()}, label_names


def sample_few_shot(train: pd.DataFrame, shots: int, seed: int) -> pd.DataFrame:
    """Pick exactly `shots` random examples per intent."""
    smallest = train["label"].value_counts().min()
    if shots > smallest:
        raise ValueError(f"En küçük niyette {smallest} örnek var, {shots} istendi.")
    sample = train.groupby("label").sample(n=shots, random_state=seed)
    return sample.reset_index(drop=True)


# --- BiLSTM için kelime sözlüğü ---


def tokenize(text: str) -> list[str]:
    """Lowercase, then split into words and punctuation marks."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


def build_vocab(texts: pd.Series, min_freq: int) -> dict[str, int]:
    """Map every word seen at least `min_freq` times to an integer id."""
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for word, count in counts.most_common():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    """Turn a message into word ids; unknown words become <unk>."""
    return [vocab.get(token, UNK_ID) for token in tokenize(text)][:max_len]


# --- Dataset ve batch oluşturma ---


class IntentDataset(Dataset):
    """Pairs of one prepared input and its intent label."""

    def __init__(self, inputs, labels: pd.Series) -> None:
        self.inputs = inputs
        self.labels = labels.tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple:
        return self.inputs[index], self.labels[index]


def collate_features(items: list[tuple]) -> dict[str, torch.Tensor]:
    """Stack TF-IDF rows into one dense batch."""
    # Matrisin tamamı yoğun halde yüzlerce MB tutar; yalnızca batch açılır.
    rows = np.vstack([row.toarray() for row, _ in items])
    return {
        "features": torch.tensor(rows, dtype=torch.float32),
        "labels": torch.tensor([label for _, label in items]),
    }


def collate_tokens(items: list[tuple]) -> dict[str, torch.Tensor]:
    """Pad token id lists to the longest message in the batch."""
    longest = max(len(ids) for ids, _ in items)
    input_ids = torch.full((len(items), longest), PAD_ID)
    attention_mask = torch.zeros(len(items), longest, dtype=torch.long)
    for i, (ids, _) in enumerate(items):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention_mask[i, : len(ids)] = 1  # 1 = gerçek token, 0 = dolgu
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.tensor([label for _, label in items]),
    }


def prepare_inputs(
    config: dict, train_texts: pd.Series, eval_texts: pd.Series
) -> tuple:
    """Return train inputs, eval inputs, collate function and input size.

    Input size is the TF-IDF feature count or the vocabulary size.
    """
    # Sözlük ve TF-IDF yalnızca eğitim metinlerinden öğrenilir; aksi halde
    # değerlendirme setinin kelimeleri modele sızmış olur.
    kind = config["input_kind"]
    if kind == "tfidf":
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), max_features=config["max_features"]
        )
        train_inputs = vectorizer.fit_transform(train_texts)
        eval_inputs = vectorizer.transform(eval_texts)
        return train_inputs, eval_inputs, collate_features, train_inputs.shape[1]

    max_len = config["max_len"]
    if kind == "words":
        vocab = build_vocab(train_texts, config["min_freq"])
        train_inputs = [encode(text, vocab, max_len) for text in train_texts]
        eval_inputs = [encode(text, vocab, max_len) for text in eval_texts]
        return train_inputs, eval_inputs, collate_tokens, len(vocab)

    if kind == "wordpiece":
        tokenizer = AutoTokenizer.from_pretrained(config["pretrained_name"])
        train_inputs, eval_inputs = (
            tokenizer(texts.tolist(), truncation=True, max_length=max_len)["input_ids"]
            for texts in (train_texts, eval_texts)
        )
        return train_inputs, eval_inputs, collate_tokens, len(tokenizer)

    raise ValueError(f"Bilinmeyen input_kind: {kind}")


def build_loaders(
    config: dict, shots: int | None, seed: int, eval_split: str
) -> tuple[DataLoader, DataLoader, int]:
    """Return the train loader, the loader of `eval_split` and the input size.

    train.py asks for 'val' and evaluate.py for 'test', so training code
    never touches the test set.
    """
    splits, _ = load_splits()
    train, evaluation = splits["train"], splits[eval_split]
    if shots is not None:
        train = sample_few_shot(train, shots, seed)

    train_inputs, eval_inputs, collate, input_size = prepare_inputs(
        config, train["text"], evaluation["text"]
    )
    train_loader = DataLoader(
        IntentDataset(train_inputs, train["label"]),
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    eval_loader = DataLoader(
        IntentDataset(eval_inputs, evaluation["label"]),
        batch_size=config["batch_size"],
        collate_fn=collate,
    )
    return train_loader, eval_loader, input_size
