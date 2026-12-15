"""ETTh1 yükleme, kronolojik bölme, ölçekleme ve pencereleme."""
import numpy as np, pandas as pd

H = 24                                       # tahmin ufku (saat)
SINIR = {"egitim": (0, 8640), "dogrulama": (8640, 11520), "test": (11520, 14400)}  # 12/4/4 ay
OT = 6                                       # hedef sütunun indeksi

def yukle(yol="data/ETTh1.csv"):
    df = pd.read_csv(yol, parse_dates=["date"])
    x = df.drop(columns="date").values.astype("float32")
    a, b = SINIR["egitim"]
    ort, std = x[a:b].mean(0), x[a:b].std(0)  # yalnız eğitim istatistikleri (sızıntı yok)
    return df, (x - ort) / std, ort, std

def pencereler(z, bolum, L):
    """X: (N, L, 7); y: son gözleme göre 24 saatlik OT değişimi; son: son OT."""
    a, b = SINIR[bolum]
    a = max(a, L)                              # doğrulama/test girdisi geçmişe uzanabilir
    t = np.arange(a, b - H + 1)
    X = np.stack([z[i - L:i] for i in t])
    son = z[t - 1, OT][:, None]
    y = np.stack([z[i:i + H, OT] for i in t]) - son
    return X, y, son, t
