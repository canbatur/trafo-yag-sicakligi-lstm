# Trafo Yağ Sıcaklığının 24 Saat Önceden LSTM ile Tahmini

**Grup:** [Muhammedcan Batur-24120205059]

## 1. Problem
Yağ sıcaklığı (OT) trafonun yük ve sağlık durumunun göstergesidir; önceden tahmini yük planlamasına ve aşırı ısınma uyarısına yardım eder. Görev: son 48 saatten sonraki 24 saatlik OT değerlerini tahmin etmek (çok adımlı regresyon).

## 2. Veri
ETTh1 (Zhou vd., Informer, AAAI 2021), kaynak: github.com/zhouhaoyi/ETDataset. 17.420 saatlik kayıt, 6 yük değişkeni + OT, eksik değer yok. OT aralığı -4,1 ile 46,0 °C, ortalama 13,3 °C. Sınıflandırma olmadığı için sınıf dağılımı ve F1 uygulanmaz.

Kronolojik bölme (12/4/4 ay, literatürdeki standart): 8.640 eğitim, 2.880 doğrulama, 2.880 test saati. Son aylar kullanılmadı. Ön işleme: eğitim istatistikleriyle z-skoru, kayan pencere, hedef = gelecekteki OT - son gözlenen OT.

## 3. İlgili çalışmalar
| Yöntem | Güçlü yön | Zayıf yön |
|---|---|---|
| ARIMA | Yorumlanabilir, az veriyle çalışır | Doğrusal, çok değişkende zorlanır |
| LSTM (Hochreiter ve Schmidhuber, 1997) / GRU (Cho vd., 2014) | Ardışık bağımlılığı öğrenir | Sıralı hesaplama, uzun ufukta zayıflayabilir |
| Informer (Zhou vd., 2021) | Uzun dizilerde verimli dikkat | Karmaşık, ayar maliyeti yüksek |
| DLinear (Zeng vd., 2023) | Çok basit, güçlü doğrusal temel | Doğrusal olmayan etkileşimi modellemez |
| PatchTST (Nie vd., 2023) | Yama tabanlı Transformer, uzun ufukta başarılı | Daha fazla hesaplama |

Bu çalışmadaki bölme ve ufuk dışındaki ayarlar makalelerle aynı olmadığından sayıları doğrudan karşılaştırılmamıştır.

## 4. Yöntem
LSTM seçildi: veri sıralıdır, kapı mekanizması geçmiş bilginin ne kadar tutulacağını öğrenir ve model küçük veri ile CPU için yeterince hafiftir.

Mimari: girdi (48×7) → LSTM(64) → Dropout(0,2) → Dense(24). Kayıp MSE, Adam (lr 3e-4, gradyan kırpma 1,0), batch 128, en fazla 25 epok, erken durdurma (sabır 4). Uzunluk, birim sayısı ve öğrenme oranı yalnız doğrulama MSE'sine göre 5 adaydan seçildi (results/arama.json).

## 5. Sonuçlar (test, 2857 pencere, °C; derin modellerde 3 tohum ortalaması)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Naif (son değer) | 1.279 | 1.700 | 0.706 |
| Mevsimsel naif (24s) | 1.526 | 1.964 | 0.608 |
| Ridge regresyon | 1.495 | 1.969 | 0.606 |
| MLP | 1.487 | 1.956 | 0.610 |
| GRU | 1.473 | 1.895 | 0.634 |
| LSTM | 1.245 | 1.647 | 0.724 |

![kayıp](results/kayip.png)
![ufuk](results/ufuk.png)
![tahmin](results/tahmin.png)

## 6. Hata analizi
- LSTM en iyi ortalamayı verdi, fakat naif tahmine göre kazanç küçüktür (MAE'de yaklaşık %2,7). 1. ve 6. saatte naif tahmin daha iyi, 24. saatte ikisi neredeyse eşittir.
- Dağılım kayması: OT ortalaması eğitimde 17,1 °C, testte 4,8 °C (yaz-kış farkı ve tek yıllık eğitim verisi).
- Tahminlerde ortalama +0,41 °C yukarı sapma var.
- En iyi doğrulama kaybına ilk epokta ulaşıldı; sonrası aşırı öğrenme göstergesidir.

## 7. Sınırlılıklar ve gelecek çalışma
Tek trafo, tek test dönemi. Takvim özellikleri, RevIN normalizasyonu, daha uzun eğitim verisi ve DLinear/PatchTST denemeleri sonraki adımlardır.
