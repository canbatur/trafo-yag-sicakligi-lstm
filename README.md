# Trafo yağ sıcaklığı tahmini (LSTM)
Python 3.12.
```bash
pip install -r requirements.txt
python test_demo.py       # demo kontrolü
streamlit run app.py      # canlı demo (kayıtlı modelle)
# baştan üretmek için:
python egit.py ara && python egit.py final && python egit.py rapor
```
veri.py: veri hazırlama · egit.py: arama, eğitim, grafikler · app.py: arayüz · RAPOR.md: teknik rapor

Veri: ETTh1, https://github.com/zhouhaoyi/ETDataset (lisans: depodaki LICENSE dosyasına bakın).
Sonuçlar donanıma göre küçük farklar gösterebilir.
