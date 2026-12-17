# Deneyler

## Protokol

1. **Bölmeler:** Resmi eğitim (10.003) ve test (3.080). Doğrulama seti eğitimden %10, `stratify=label`, `random_state=42`. Bölmeler bir kez üretilir ve tüm modeller aynısını kullanır.
2. **Az veri:** Eğitim bölmesinden niyet başına 10 ve 30 örnek (her seed için ayrı örneklem). Doğrulama ve test setleri değişmez.
3. **Seed:** 42, 43, 44. Sonuç = ortalama ± standart sapma.
4. **Model seçimi:** Doğrulama macro F1'ine göre en iyi epoch. Test seti yalnızca bu checkpoint ile, bir kez.
5. **Kayıt:** `src/train.py` her çalıştırmada `results/tables/runs.csv` dosyasına bir satır ekler; buradaki skorlar **doğrulama** skorudur. Test skorlarını yalnızca `src/evaluate.py` üretir: `test_results.csv` (her seed) ve `summary.csv` (ortalama ± standart sapma).

## Deney matrisi

| # | Model | Veri | Seed sayısı | Sorumlu | Durum |
|---|---|---|---|---|---|
| E1 | MLP | Tam | 3 | Osman | Bekliyor |
| E2 | BiLSTM | Tam | 3 | Osman | Bekliyor |
| E3 | BiLSTM + attention | Tam | 3 | Osman | Bekliyor |
| E4 | BERT | Tam | 3 | Arda | Bekliyor |
| E5 | MLP, BiLSTM | 10 ve 30 örnek | 3 | Osman | Bekliyor |
| E6 | BERT | 10 ve 30 örnek | 3 | Arda | Bekliyor |

## Metrikler

- Doğruluk (accuracy): makaleyle doğrudan kıyaslanan ana sayı
- Macro F1: tüm niyetlere eşit ağırlık
- Karışıklık matrisi ve en çok karıştırılan 10 niyet çifti
- Eğitilebilir parametre sayısı, eğitim süresi
- Eğitim ve doğrulama kayıp eğrileri

## Referans makaleyle karşılaştırma

Makaledeki BANKING77 sonuçlarını (tam veri, 10 ve 30 örnek) PDF'ten bu tabloya elle aktarın; kaynak tablo numarasını yazın.

| Kaynak | Model | Tam veri | 10 örnek | 30 örnek |
|---|---|---|---|---|
| Makale, Tablo ? | BERT-Fixed | | | |
| Makale, Tablo ? | BERT-Tuned | | | |
| Makale, Tablo ? | En iyi model | | | |
| Bizim | BERT | | | |
| Bizim | BiLSTM | | | |
| Bizim | MLP | | | |

## Sonuç günlüğü

Her önemli değişiklik ve bulgu tarihle buraya yazılır (rapordaki Tartışma bölümünün ham malzemesi).

| Tarih | Kim | Ne denendi | Sonuç / not |
|---|---|---|---|
| | | | |
