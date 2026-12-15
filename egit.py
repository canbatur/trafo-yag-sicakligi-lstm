"""Kullanım: python egit.py ara | python egit.py final | python egit.py rapor"""
import sys, json, time, numpy as np, tensorflow as tf, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import layers as K
from sklearn.linear_model import Ridge
from veri import *

df, z, ort, std = yukle()

def kur(tur, L, birim=64, lr=1e-3, dropout=0.2):
    g = K.Input((L, 7))
    if tur == "MLP":
        h = K.Dense(birim, activation="relu")(K.Flatten()(g))
    else:
        h = getattr(K, tur)(birim)(g)
    cikis = K.Dense(H, kernel_initializer="zeros")(K.Dropout(dropout)(h))
    m = tf.keras.Model(g, cikis)
    m.compile(tf.keras.optimizers.Adam(lr, clipnorm=1.0), loss="mse")
    return m

def egit(tur, L, birim, lr, tohum=0, epok=25):
    tf.keras.utils.set_random_seed(tohum)
    X, y, *_ = pencereler(z, "egitim", L)
    Xv, yv, *_ = pencereler(z, "dogrulama", L)
    m = kur(tur, L, birim, lr)
    es = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
    h = m.fit(X, y, validation_data=(Xv, yv), batch_size=128, epochs=epok, callbacks=[es], verbose=0)
    return m, h.history

def olc(tahmin, gercek):                      # ölçekli değerlerden °C metrikleri
    e = (tahmin - gercek) * std[OT]
    g = gercek * std[OT]
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())),
            "R2": float(1 - (e**2).sum() / ((g - g.mean())**2).sum())}

if sys.argv[1] == "ara":                      # hiperparametre araması: yalnız doğrulama kümesi
    sonuc = []
    for L, birim, lr in [(48,32,1e-3), (48,64,1e-3), (96,32,1e-3), (96,64,1e-3), (48,64,3e-4)]:
        t0 = time.time()
        m, h = egit("LSTM", L, birim, lr)
        sonuc.append({"L": L, "birim": birim, "lr": lr, "val_mse": min(h["val_loss"]), "epok": len(h["loss"])})
        print(sonuc[-1], round(time.time() - t0), "sn", flush=True)
        json.dump(sonuc, open("results/arama.json", "w"), indent=1)

elif sys.argv[1] == "final":
    en = min(json.load(open("results/arama.json")), key=lambda r: r["val_mse"])
    L = en["L"]
    Xt, yt, son, t = pencereler(z, "test", L)
    gercek = yt + son
    R = {"ayar": en, "test_pencere": len(t), "modeller": {}}
    R["modeller"]["Naif (son değer)"] = olc(np.repeat(son, H, 1), gercek)
    R["modeller"]["Mevsimsel naif (24s)"] = olc(np.stack([z[i-24:i, OT] for i in t]), gercek)
    X, y, *_ = pencereler(z, "egitim", L)
    Xv, yv, sv, _ = pencereler(z, "dogrulama", L)
    f = lambda A: A.reshape(len(A), -1)
    alfa = min([0.1,1,10,100,1000], key=lambda a: ((Ridge(a).fit(f(X), y).predict(f(Xv)) - yv)**2).mean())
    R["modeller"]["Ridge regresyon"] = olc(Ridge(alfa).fit(f(X), y).predict(f(Xt)) + son, gercek)
    tahminler = {}
    for tur in ["MLP", "GRU", "LSTM"]:
        skor = []
        for tohum in range(3):
            m, h = egit(tur, L, en["birim"], en["lr"], tohum)
            p = m.predict(Xt, verbose=0) + son
            skor.append(olc(p, gercek))
            if tur == "LSTM" and tohum == 0:  # demo modeli: sabit tohum, teste bakılarak seçilmez
                m.save("models/lstm.keras"); tahminler["p"] = p; R["gecmis"] = h
        R["modeller"][tur] = {k: float(np.mean([s[k] for s in skor])) for k in skor[0]}
        R["modeller"][tur]["MAE_std"] = float(np.std([s["MAE"] for s in skor]))
        print(tur, R["modeller"][tur], flush=True)
    np.savez("results/test_tahmin.npz", p=tahminler["p"], y=gercek, t=t)
    json.dump(R, open("results/metrikler.json", "w"), indent=1, ensure_ascii=False)

else:
    R = json.load(open("results/metrikler.json")); d = np.load("results/test_tahmin.npz")
    p, y = d["p"]*std[OT]+ort[OT], d["y"]*std[OT]+ort[OT]
    def kaydet(ad):
        plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"results/{ad}.png", dpi=150); plt.close()
    plt.figure(figsize=(8,4))
    plt.plot(R["gecmis"]["loss"], label="eğitim"); plt.plot(R["gecmis"]["val_loss"], label="doğrulama")
    plt.xlabel("epok"); plt.ylabel("MSE (ölçekli)"); kaydet("kayip")
    plt.figure(figsize=(8,4))
    plt.plot(y[:336,0], label="gerçek"); plt.plot(p[:336,0], label="LSTM (1 saat ileri)"); plt.plot(np.r_[[np.nan]*23, p[:313,23]], label="LSTM (24 saat ileri)")
    plt.xlabel("saat"); plt.ylabel("OT (°C)"); kaydet("tahmin")
    ufuk = np.abs(p-y).mean(0); naif = np.abs(y - np.r_[y[:1,0], y[:-1,0]][:,None]).mean(0)
    plt.figure(figsize=(8,4)); plt.plot(range(1,25), ufuk, label="LSTM"); plt.plot(range(1,25), naif, label="naif")
    plt.xlabel("tahmin ufku (saat)"); plt.ylabel("MAE (°C)"); kaydet("ufuk")
    zaman = df["date"].values[d["t"]]
    ay = zaman.astype("datetime64[M]").astype(str); hata = (p-y)
    R["hata"] = {"ufuk_1_6_24": [float(ufuk[i]) for i in (0,5,23)], "naif_1_6_24": [float(naif[i]) for i in (0,5,23)],
                 "sapma": float(hata.mean()), "aylik_MAE": {a: float(np.abs(hata[ay==a]).mean()) for a in np.unique(ay)},
                 "donemler": {k: [str(df.date[a]), str(df.date[b-1])] for k,(a,b) in SINIR.items()},
                 "OT": [float(df.OT.min()), float(df.OT.mean()), float(df.OT.max())],
                 "OT_bolum_ort": {k: float(df.OT[a:b].mean()) for k,(a,b) in SINIR.items()},
                 "eksik": int(df.isna().sum().sum())}
    json.dump(R, open("results/metrikler.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k:v for k,v in R.items() if k!="gecmis"}, ensure_ascii=False), len(R["gecmis"]["loss"]))
