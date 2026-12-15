"""Canlı demo:  streamlit run app.py"""
import numpy as np, pandas as pd, streamlit as st, tensorflow as tf
from veri import yukle, H, OT, SINIR

st.set_page_config(page_title="Trafo Yağ Sıcaklığı Tahmini", layout="wide")

@st.cache_resource
def hazirla():
    df, z, ort, std = yukle()
    return df, z, ort, std, tf.keras.models.load_model("models/lstm.keras")

df, z, ort, std, model = hazirla()
L = model.input_shape[1]
st.title("Trafo yağ sıcaklığı: 24 saat ileri tahmin (LSTM)")
a, b = SINIR["test"]
i = st.slider("Tahminin başladığı saat (test kümesi)", a, b - H, a + 200)
st.caption(f"Başlangıç: {df.date[i]} · Girdi: önceki {L} saat, 7 değişken")

son = z[i - 1, OT]
tahmin = (model.predict(z[i - L:i][None], verbose=0)[0] + son) * std[OT] + ort[OT]
gercek = df.OT.values[i:i + H]

tablo = pd.DataFrame(index=df.date[i - L:i + H])
tablo["geçmiş"] = np.r_[df.OT.values[i - L:i], [np.nan] * H]
tablo["gerçek"] = np.r_[[np.nan] * L, gercek]
tablo["LSTM tahmini"] = np.r_[[np.nan] * L, tahmin]
st.line_chart(tablo, y_label="OT (°C)")

c1, c2, c3 = st.columns(3)
c1.metric("LSTM MAE (bu pencere)", f"{np.abs(tahmin - gercek).mean():.2f} °C")
c2.metric("Naif MAE (bu pencere)", f"{np.abs(df.OT.values[i-1] - gercek).mean():.2f} °C")
c3.metric("24 saat sonrası tahmin", f"{tahmin[-1]:.1f} °C")
