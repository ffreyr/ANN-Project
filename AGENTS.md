# AGENTS.md

Yapay Sinir Ağları dersi projesi: BANKING77'de MLP, BiLSTM ve BERT ile niyet sınıflandırması. Kapsam `docs/PRD.md`, model ayrıntıları `docs/MODELS.md`, deney kuralları `docs/EXPERIMENTS.md` içinde. Kod yazmadan önce ilgili dokümanı oku.

IMPORTANT: Hocanın şartı yöntemlerin öğrencilerin kendi koduyla uygulanması. Öğrenciler her satırı sunumda açıklayabilmeli. Kod yazarken ne yaptığını ve nedenini kısaca açıkla.

## Kurulum ve komutlar

- Kurulum: `pip install -r requirements.txt`
- Eğitim: `python -m src.train --model {mlp,bilstm,bilstm_attn,bert} --seed 42 [--shots 10|30]`
- Değerlendirme: `python -m src.evaluate`
- Hedef ortam: Google Colab, T4 GPU, Python 3.10+

## Kod kuralları

- `transformers`'tan yalnızca `AutoTokenizer` ve `AutoModel` kullanılır. `Trainer`, `pipeline` ve hazır sınıflandırma başlıkları kullanılmaz; sınıflandırma katmanı `src/models/bert_clf.py` içinde yazılır.
- MLP, BiLSTM ve attention katmanı PyTorch ile sıfırdan yazılır. `nn.MultiheadAttention` kullanılmaz.
- Tek eğitim döngüsü `src/train.py` içindedir. Modele özel eğitim döngüsü yazılmaz; modeller ortak arayüzü uygular: `forward(batch) -> logits`.
- Test seti yalnızca final değerlendirmede, en iyi checkpoint ile bir kez kullanılır. Hiperparametre seçimi doğrulama setiyle yapılır.
- Her çalıştırmada `src/utils.py` içindeki `set_seed` çağrılır (`random`, `numpy`, `torch`).
- Her çalıştırma `results/tables/runs.csv` dosyasına bir satır ekler: `model, shots, seed, accuracy, macro_f1, params, train_time_s`.
- Hiperparametreler komut satırı argümanı ya da `docs/MODELS.md`'deki varsayılanlarla eşleşen bir config sözlüğüdür. Sihirli sayı yok.

## Stil

- Python, PEP 8, İngilizce adlar (`snake_case`), tip ipuçları ve kısa docstring.
- Yorumlar Türkçe olabilir; "ne"yi değil "neden"i anlatır.
- Küçük, okunur fonksiyonlar. Öğrencinin anlayamayacağı kadar soyut yapı kurma.

## Sınırlar

- Yeni dosya, klasör veya bağımlılık eklemeden önce sor.
- `data/`, `checkpoints/` ve büyük çıktılar git'e girmez (`.gitignore`).
- Klasör yapısını değiştirme.

## Ekip

- Arda: `src/data.py`, `src/train.py`, `src/evaluate.py`, `src/utils.py`, `src/models/bert_clf.py`
- Osman: `src/models/mlp.py`, `src/models/bilstm.py`, az veri deneyleri
