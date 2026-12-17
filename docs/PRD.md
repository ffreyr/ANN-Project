# PRD: BANKING77 Niyet Sınıflandırması

## Problem

Bankacılık sohbet botları, müşterinin serbest metinle yazdığı mesajın hangi işlemle ilgili olduğunu (niyetini) anlamak zorundadır. 77 niyetin birbirine yakın olduğu (ör. `card_arrival` ve `card_delivery_estimate`) tek alanlı bir veri setinde bu iş zordur.

## Amaç

Aynı veri ve aynı eğitim koşullarında MLP, BiLSTM ve BERT'in niyet sınıflandırma başarısını karşılaştırmak; sonuçları referans makaleyle kıyaslamak.

## Araştırma soruları

1. Kelime sırasını görmeyen MLP ile sırayı okuyan BiLSTM arasında ne kadar fark var?
2. Önceden eğitilmiş BERT, sıfırdan eğitilen modellere göre ne kazandırıyor ve bunun bedeli (parametre, süre) ne?
3. Referans makale, tam BERT ince ayarının niyet tespitinde her zaman en iyi yol olmadığını savunuyor. Az veride (niyet başına 10 ve 30 örnek) bizim sonuçlarımız bunu destekliyor mu?
4. Kendi yazdığımız attention katmanı BiLSTM'e katkı sağlıyor mu?

## Kapsam

**Var:** 4 model (MLP, BiLSTM, BiLSTM + attention, BERT), tam veri ve 2 az veri ayarı, 3 seed, hata analizi, IEEE rapor, 10 dakikalık sunum.

**Yok:** Arayüz veya canlı bot, Türkçe veri, makaledeki USE/ConveRT encoder'larının yeniden uygulanması, hiperparametre taraması (yalnızca doğrulama setine bakarak küçük ayarlar).

## Veri

BANKING77 ([Hugging Face](https://huggingface.co/datasets/PolyAI/banking77)): eğitim 10.003, test 3.080, 77 sınıf, CC BY 4.0.

## Başarı ölçütleri

- Dört model aynı bölmeler ve aynı eğitim kodu ile çalışıyor.
- Her sonuç 3 seed ortalaması ± standart sapma olarak raporlanıyor.
- Sonuç tablosu referans makalenin tablosuyla yan yana konuyor; farklar Tartışma'da açıklanıyor.
- Teslim 25.12.2026 saat 12.00'den önce: Word rapor + kaynak kod, tek zip.

## Kısıtlar

- Hocanın şartı: yöntemler kendi kodumuzla uygulanır.
- Donanım: Google Colab ücretsiz T4 GPU.
- Süre: 17–25 Aralık 2026.

## Referanslar

- Casanueva vd. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/). NLP4ConvAI, ACL.
- Devlin vd. (2019). [BERT](https://aclanthology.org/N19-1423/). NAACL-HLT.
