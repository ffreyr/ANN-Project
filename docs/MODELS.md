# Modeller

Tüm modeller aynı arayüzü uygular: `forward(batch) -> logits` (boyut: `[batch, 77]`). Kayıp fonksiyonu cross-entropy, optimizer AdamW. Aşağıdaki değerler başlangıç ayarıdır; değişiklikler yalnızca doğrulama setine bakılarak yapılır ve `EXPERIMENTS.md`'ye yazılır.

## MLP (`src/models/mlp.py`) · Osman

| Ayar | Değer |
|---|---|
| Girdi | TF-IDF, unigram + bigram, en fazla 20.000 özellik (scikit-learn ile, yalnızca eğitim setine fit) |
| Katmanlar | Linear(20000→512) → ReLU → Dropout(0.3) → Linear(512→256) → ReLU → Dropout(0.3) → Linear(256→77) |
| Öğrenme oranı | 1e-3 |
| Batch | 64 |
| Epoch | en fazla 30, early stopping sabrı 5 |

## BiLSTM (`src/models/bilstm.py`) · Osman

| Ayar | Değer |
|---|---|
| Tokenizasyon | Küçük harf, boşluk ve noktalama ile bölme; sözlük eğitim setinden, en az 2 geçen kelimeler; `<pad>` ve `<unk>` |
| Embedding | 300 boyut, rastgele başlatma |
| LSTM | Çift yönlü, 1 katman, gizli boyut 128 (çıktı 256) |
| Havuzlama | Zaman boyunca max pooling (padding maskeli) |
| Sınıflandırıcı | Dropout(0.3) → Linear(256→77) |
| Öğrenme oranı | 1e-3 |
| Batch / en fazla uzunluk | 64 / 64 token |
| Epoch | en fazla 30, early stopping sabrı 5 |

## BiLSTM + attention · Osman

BiLSTM ile aynı; max pooling yerine kendi yazdığımız toplamsal (additive) attention:

- `u_t = tanh(W h_t + b)`, `α_t = softmax(v·u_t)` (padding konumları maskeli), `c = Σ α_t h_t`
- `c` sınıflandırıcıya gider; `α` değerleri hata analizinde görselleştirilir.

## BERT (`src/models/bert_clf.py`) · Arda

| Ayar | Değer |
|---|---|
| Ön eğitimli model | `bert-base-uncased` (`AutoModel`, `AutoTokenizer`) |
| Sınıflandırma başlığı | [CLS] çıktısı → Dropout(0.1) → Linear(768→77), kendi kodumuz |
| Öğrenme oranı | 2e-5, ilk %10 adımda ısınma, sonra doğrusal azalma |
| Batch / en fazla uzunluk | 32 / 64 token (bellek yetmezse 16) |
| Epoch | 4 (az veride 10–15), doğrulamaya göre en iyi checkpoint |

## Karşılaştırmada raporlanacak

Her model için: eğitilebilir parametre sayısı, bir epoch süresi (T4), toplam eğitim süresi.
