# DSA 101 Introduction to Data Science · Fall 2026
## Stage 2 of 3: Checkpoint Presentation & Submission Master Guide

---

## 📌 Executive Summary (Yönetici Özeti)

* **Etkinlik:** DSA 101 Checkpoint Sunumu (30 Kasım Pazartesi)
* **Süre Kuralı:** **Kesinlikle 6 Dakika Sunum (Hard Stop)** + 4 Dakika Soru-Cevap (Q&A).
* **Format:** Maksimum 7 sunum slaytı (biz tam 6 slayt kullandık) + 3 ek slayt Project Card = **Toplam 9 Slayt**.
* **Teslim Dosyası:** Teams kanalına yüklenecek tek bir PDF: `Fun_Society_Checkpoint.pdf` (Rubric formatı: `TeamName_Checkpoint.pdf`). Takımdaki her öğrenci aynı PDF'i kendi hesabından yüklemelidir.
* **Ana Başarılar:**
  1. Proposal'daki 1.000 satırlık yapay Kaggle verisindeki tavan etkisi (100 puan kısıtı) nedeniyle, projenin tamamı **Nature Scientific Data** kaynaklı, 32.593 öğrencilik ve 10.6 milyon tıklama içeren **OULAD (Open University Learning Analytics Dataset)** gerçek veri tabanına taşınmıştır.
  2. 7 ilişkisel tablo 8 saniyede 34 analitik feature içeren tek bir master tabloya dönüştürülmüştür (`data/oulad_student_master.csv`).
  3. **Ana Figür (The Star Figure):** Üstün başarı gösteren öğrenciler ile dersi bırakanlar arasında **8.5 katlık etkileşim uçurumu** ve ilk 30 günde anlamlı korelasyon (**Pearson $r = +0.22, p < 0.001$**) belgelenmiştir.
  4. **Prediction Baseline & Beyond the Course:** 6.519 öğrencilik test setinde (%20 held-out test split, sıfır veri sızıntısı):
     * Demografik Baseline: $\text{ROC-AUC} = 0.645$
     * Day-30 Early Warning Model: $\text{ROC-AUC} = \mathbf{0.784}$ ($+13.9$ AUC puanı artış)
     * Explainable AI (Beyond the course ilk çıktısı): İlk 30 günün tıklama alışkanlıkları modelin tahmin gücünün **%73.9'unu** tek başına oluşturmakta, demografiyi geride bırakmaktadır.
  5. **Risk & Fallback:** Erken tıklamaların sosyo-ekonomik dezavantajları yansıtma riski tanımlanmış ve `imd_band` üzerinden demografik denklik / subgroup fairness denetimi B planı olarak sunulmuştur.

---

## 📁 Üretilen ve Güncellenen Dosyalar

1. **Sunum ve Rapor PDF'i (Teams'e Yüklenecek):**
   * [Fun_Society_Checkpoint.pdf](file:///c:/Users/arif/OneDrive/Desktop/101%20project/Fun_Society_Checkpoint.pdf) (16:9 Widescreen, 9 Slayt, 2.0 MB)
   * *(Ayrıca kopya olarak [C:/Users/arif/Downloads/Fun_Society_Checkpoint.pdf](file:///c:/Users/arif/Downloads/Fun_Society_Checkpoint.pdf) konumuna bırakıldı).*
2. **PowerPoint Sunumu (Yazı Rengi Hatası Düzeltilmiş):**
   * [Fun_Society_Checkpoint.pptx](file:///c:/Users/arif/OneDrive/Desktop/101%20project/Fun_Society_Checkpoint.pptx) (Slayt 3'teki beyaz üstüne beyaz yazı hatası giderildi, tablo görünür yapıldı).
3. **Yeni Üretilen Görseller:**
   * [oulad_checkpoint_figure.png](file:///c:/Users/arif/OneDrive/Desktop/101%20project/oulad_checkpoint_figure.png) (Star Figure: Engagement Gradient & Early Signal)
   * [oulad_checkpoint_beyond_figure.png](file:///c:/Users/arif/OneDrive/Desktop/101%20project/oulad_checkpoint_beyond_figure.png) (Beyond the Course: ROC Curve Benchmark & Feature Importance)
4. **Kod ve Pipeline Dosyaları:**
   * `data/build_oulad_master.py` (10.6M tıklamayı 8 saniyede birleştiren pipeline)
   * `data/generate_checkpoint_figure.py` (Star figure çizici)
   * `generate_presentation_deck.py` (9 slaytlık PDF'i üreten HTML5/Edge motoru)

---

## 🎤 6 Dakikalık Sunum Dağılımı ve Zaman Yönetimi

> **Önemli Kural:** 6. dakikada Salih Sarp hoca süreyi kesin olarak keser (hard stop). Bu yüzden 5 dakika 20 saniyede bitirip 40 saniye güvenlik marjı bırakacak şekilde prova yapıldı.

* **Slayt 1 (50s) — M. Mansur Güney:**
  Araştırma sorusu, terk oranı (%52.8) ve sorunun "HAYIR" çıkma koşulu ($p \ge 0.05$ veya AUC $\le 0.50$).
* **Slayt 2 (50s) — M. Besim Güçlü:**
  Proposal'daki Kaggle verisinde yakalanan 100 puan tavan etkisi ve yapay sıfır korelasyon; OULAD gerçek veri setine geçişin bilimsel gerekçesi.
* **Slayt 3 (50s) — Burak Bostancı:**
  32.593 satırlık master tablo, "bir satırın anlamı", temizlikte çözülen problem (ön kayıt iptalleri ve ağırlıklı notlar) ve 8.5 katlık tıklama ayrışması tablosu.
* **Slayt 4 (65s) — Mansur & Besim:**
  Star Figure (Figür 1). Panel A'daki 8.5 katlık uçurum, Panel B'deki $r = +0.22, p < 0.001$ korelasyonu. "What it does not show" (nedensellik iddia edilmediği, tıklama derinliği) dürüstçe vurgulanır.
* **Slayt 5 (65s) — Besim & Burak:**
  Beyond the Course (Figür 2). Held-out test setinde Demografik baseline ($0.645$) vs Day-30 model ($0.784$). Random Forest Feature Importance ile erken alışkanlıkların tahmin gücünün %73.9'unu oluşturduğu ilk çıktısı.
* **Slayt 6 (40s) — Burak Bostancı:**
  Final yol haritası (tarihleriyle: 5 Dec, 12 Dec, 18 Dec, 21 Dec), en büyük risk (sosyoekonomik önyargı) ve B planı (subgroup fairness / demografik denklik denetimi).

---

## 🛡️ Soru-Cevap (4 Dakika Q&A) Savunma Stratejisi

1. **S: "Neden dönem ortasında veri setinizi değiştirdiniz?"**
   * *Yanıt:* "Kaggle veri setindeki 100 tavan etkisini ve yapay sıfır korelasyonu teşhis etmek dürüst veri biliminin bir gereğidir. Sentetik bir hatayı savunmak yerine, 10.6 milyon satırlık hakemli Nature Scientific Data (OULAD) veri tabanına geçerek çalışmamızı gerçek bilimsel temele oturttuk."
2. **S: "İlk 30 gün verisiyle model kurarken veri sızıntısı (leakage) olmadığından nasıl emin oldunuz?"**
   * *Yanıt:* "Boru hattımızda tıklamaları kesin tarihlere göre ayırdık. Modelimizde sadece 0-30. gün arasındaki tıklamaları ve dönem öncesi hazırlığı kullandık. 30. günden sonraki tıklamalar, final sınavı notu veya dönem sonu not ortalaması kesinlikle erken tahmin modeline sokulmadı. Testi de %20'lik ayrı (held-out) test setinde yaptık."
3. **S: "Tıklama sayısı öğrenmeyi doğrudan kanıtlar mı?"**
   * *Yanıt:* "Hayır, sunumumuzda da açıkça belirttiğimiz gibi nedensellik iddia etmiyoruz. Tıklama sayısı öğrencinin motivasyonunu ve erken çalışma alışkanlığını temsil eden güçlü bir erken uyarı sinyalidir; amacımız notu belirlemek değil, 30. günde risk altındaki öğrenciyi üniversite danışmanlarına erkenden bildirmektir."
