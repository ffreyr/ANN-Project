# BANKING77 Niyet Sınıflandırması: MLP, BiLSTM ve BERT Karşılaştırması

Yapay Sinir Ağları dersi dönem projesi · Arda Kaya, Osman [Soyad] · Teslim: 25.12.2026, 12.00

Banka müşterilerinin sohbet botuna yazdığı mesajları 77 niyetten birine (kart kaybı, para transferi, bakiye sorgulama vb.) sınıflandıran üç sinir ağını aynı koşullarda eğitip karşılaştırıyoruz. Sonuçlarımızı referans makaleyle hem tam veride hem de az veride (niyet başına 10 ve 30 örnek) kıyaslıyoruz.

## Modeller

| Model | Girdi | Not |
|---|---|---|
| MLP | TF-IDF vektörü | Taban model, kelime sırasını görmez |
| BiLSTM | Kelime dizisi | Sıfırdan yazıldı |
| BiLSTM + attention | Kelime dizisi | Attention katmanı da sıfırdan |
| BERT (`bert-base-uncased`) | WordPiece token'ları | Hazır ağırlıklar, ince ayar döngüsü bizim |

## Veri seti

[BANKING77](https://huggingface.co/datasets/PolyAI/banking77): 77 niyet, eğitim 10.003 ve test 3.080 örnek, alanlar `text` ve `label`, lisans CC BY 4.0. Doğrulama seti eğitim setinden %10 oranında, sınıf oranları korunarak ayrılır.

## Kurulum

```bash
pip install -r requirements.txt
```

Colab'da `notebooks/run_all.ipynb` dosyasını açın ve çalışma zamanını GPU (T4) seçin.

## Çalıştırma

```bash
python -m src.train --model mlp --seed 42
python -m src.train --model bilstm --seed 42
python -m src.train --model bilstm_attn --seed 42
python -m src.train --model bert --seed 42
python -m src.train --model bert --shots 10 --seed 42   # az veri
python -m src.evaluate                                   # tablolar ve grafikler
```

## Klasör yapısı

```
ysa-proje/
├── AGENTS.md            # AI kodlama araçları için proje kuralları
├── CLAUDE.md            # Claude Code: AGENTS.md'yi içe aktarır
├── README.md
├── requirements.txt
├── docs/
│   ├── PRD.md           # problem, kapsam, başarı ölçütleri
│   ├── MODELS.md        # model mimarileri ve hiperparametreler
│   ├── EXPERIMENTS.md   # deney protokolü ve sonuç kayıtları
│   ├── TASKS.md         # görev dağılımı ve takvim
│   └── REPORT_PLAN.md   # IEEE rapor ve sunum planı
├── src/
│   ├── data.py          # yükleme, bölme, az veri alt kümeleri, tokenizasyon
│   ├── train.py         # ortak eğitim döngüsü
│   ├── evaluate.py      # metrikler, karışıklık matrisi, grafikler
│   ├── utils.py         # seed, loglama, checkpoint
│   └── models/          # mlp.py, bilstm.py, bert_clf.py
├── notebooks/           # keşif ve run_all.ipynb
├── data/                # yerel veri önbelleği (git'e girmez)
├── checkpoints/         # model ağırlıkları (git'e girmez)
├── results/
│   ├── tables/          # deney sonuçları (CSV)
│   └── figures/         # grafikler (PNG)
└── report/              # IEEE Word raporu ve sunum
```

## Sonuçlar

Deneyler tamamlanınca doldurulacak (ayrıntı: `docs/EXPERIMENTS.md`).

| Model | Tam veri doğruluk | 10 örnek | 30 örnek |
|---|---|---|---|
| MLP | | | |
| BiLSTM | | | |
| BiLSTM + attention | | | |
| BERT | | | |

## Kaynaklar

- Casanueva vd. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/). NLP4ConvAI, ACL, 38–45.
- Devlin vd. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/). NAACL-HLT, 4171–4186.
