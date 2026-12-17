"""BERT üzerine kendi yazdığımız sınıflandırma başlığı."""

import torch
from torch import nn
from transformers import AutoModel


class BertClassifier(nn.Module):
    """Pretrained BERT encoder -> [CLS] vector -> dropout -> linear layer."""

    def __init__(self, pretrained_name: str, num_classes: int, dropout: float) -> None:
        super().__init__()
        # BERT'in hazır "pooler" katmanını kapatıyoruz: [CLS] vektörünü doğrudan
        # alıyoruz, kullanılmayan katman parametre sayısını şişirmesin.
        self.encoder = AutoModel.from_pretrained(
            pretrained_name, add_pooling_layer=False
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return one score per intent, shape [B, num_classes]."""
        output = self.encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        # last_hidden_state: [B, T, 768]. [CLS] her zaman ilk sıradadır.
        cls_vector = output.last_hidden_state[:, 0]
        # Softmax yok: cross-entropy kaybı onu kendi içinde uygular.
        return self.classifier(self.dropout(cls_vector))
