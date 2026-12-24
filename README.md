# Görsel Doğrulama ve Yaş Tahmini

Yüklenen görselde sahtecilik izi arayan, kişileri sayan ve yaş aralığı tahmin eden uygulama.
Yazılım Sınama dersi projesidir.

| Kullanıcı hikâyesi | Çözüm |
|---|---|
| US-1 Görsel yükleme | JPEG, PNG, GIF, BMP, WEBP, TIFF |
| US-2 Kopyala-taşı tespiti | SIFT, AKAZE, ORB |
| US-3 Yapay zekâ tespiti | Xception, CNN + LSTM |
| US-4 AI etiketi | EXIF, PNG alanları, IPTC, C2PA varlığı |
| US-5 Kişi sayısı | YOLOv8 |
| US-6 Yaş tahmini | YuNet + ViT |

## Kurulum ve çalıştırma

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run uygulama.py
```

Model ağırlıkları depoda yer almaz. `modeller/` klasöründe şunlar bulunmalıdır:
`yolov8n.pt`, `face_detection_yunet_2023mar.onnx`, `xception.pt`, `cnn_lstm.pt`.
Son ikisi `egitim/egit.py` ile üretilir.

## Testler

```
python -m pytest
```

## Model sonuçları

Eğitimde kullanılmayan 1.750 görselde:

| Model | Doğruluk | F1 | AUC |
|---|---|---|---|
| Xception | %85,9 | 0,868 | 0,946 |
| CNN + LSTM | %77,8 | 0,764 | 0,869 |

Sonuçlar tahmindir, kesin kanıt değildir. Ayrıntılar ve sınırlamalar
`dokumanlar/STD_Test_Dokumani.docx` içindedir.

## Yapay zekâ kullanımı

Kodlama, test ve dokümantasyonda Claude Code'dan yararlanılmıştır.
