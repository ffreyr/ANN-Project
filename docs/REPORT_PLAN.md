# Rapor ve Sunum Planı

## Rapor (IEEE Word şablonu, `report/` klasöründe)

| Bölüm | İçerik | Yazan | Kaynak dosya |
|---|---|---|---|
| Özet (Abstract) | Problem, yöntem, ana sonuç, 150–200 kelime | Arda | Hepsi |
| Giriş | Sohbet botlarında niyet tespiti, araştırma soruları, ilgili çalışmalar (Casanueva 2020, Devlin 2019) | Arda | `docs/PRD.md` |
| Veri Seti | BANKING77 özellikleri, sınıf dağılımı ve mesaj uzunluğu grafikleri, bölmeler, ön işleme | Osman | `docs/EXPERIMENTS.md` |
| Metot | MLP, BiLSTM, attention, BERT; ortak eğitim döngüsü; şekil: üç model yan yana | Osman (MLP/BiLSTM), Arda (BERT/attention) | `docs/MODELS.md` |
| Deneysel Sonuçlar | Tam veri ve az veri tabloları (ortalama ± std), kayıp eğrileri, karışıklık matrisi | Osman | `results/` |
| Tartışma | Makaleyle karşılaştırma, karıştırılan niyetler, doğruluk/maliyet dengesi, sınırlılıklar | Arda | `docs/EXPERIMENTS.md` günlüğü |
| Sonuç | 3–4 cümlelik özet ve gelecek çalışma | Birlikte | |
| Kaynaklar | IEEE formatında | Birlikte | |

Şekiller `results/figures/` klasöründen alınır, 300 dpi PNG.

## Sunum (en fazla 10 dakika, 8 slayt)

| # | Slayt | Sunan |
|---|---|---|
| 1 | Problem: müşteri yazıyor, bot niyetini anlamalı | Osman |
| 2 | Veri seti ve örnek mesajlar | Osman |
| 3 | Üç model tek şekilde | Osman |
| 4 | Deney düzeni | Osman |
| 5 | Tam veri sonuçları | Arda |
| 6 | Az veri sonuçları ve makaleyle karşılaştırma | Arda |
| 7 | Hata analizi: karıştırılan niyetler, attention görseli | Arda |
| 8 | Çıkarımlar ve sınırlılıklar | Arda |

## Teslim kontrol listesi

- [ ] Rapor Word formatında, IEEE şablonunda
- [ ] Kaynak kodlar ve README
- [ ] Tüm dosyalar tek klasörde, `ÖğrNo.zip`
- [ ] Yüklendi (25.12.2026, 12.00'den önce)
