"""User Story 5 ve 6: kişi sayısının ve yüzlerden yaş aralığının tahmini."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

MODEL_KLASORU = Path(__file__).resolve().parents[2] / "modeller"
YAS_MODELI = "dima806/fairface_age_image_detection"
YAS_SURUMU = "4e02ab8057ea7fd74b1670940995c5dfda3e6ec0"
KISI_SINIFI = 0

Kutu = tuple[int, int, int, int]


@dataclass(frozen=True)
class YasTahmini:
    kutu: Kutu
    aralik: str
    guven: float


def yuz_kirp(rgb: np.ndarray, kutu: Kutu, pay: float = 0.25) -> np.ndarray:
    """Yüzü çevresinden biraz pay bırakarak, görsel sınırlarını aşmadan kırpar."""
    x1, y1, x2, y2 = kutu
    px, py = int((x2 - x1) * pay), int((y2 - y1) * pay)
    yukseklik, genislik = rgb.shape[:2]
    return rgb[max(0, y1 - py):min(yukseklik, y2 + py), max(0, x1 - px):min(genislik, x2 + px)]


class KisiSayici:
    """COCO ile eğitilmiş YOLOv8 modelinin yalnızca 'person' sınıfını kullanır."""

    def __init__(self, agirlik: Path = MODEL_KLASORU / "yolov8n.pt"):
        from ultralytics import YOLO

        self._model = YOLO(str(agirlik))

    def bul(self, rgb: np.ndarray, guven: float = 0.4) -> list[Kutu]:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sonuc = self._model.predict(bgr, classes=[KISI_SINIFI], conf=guven, verbose=False)[0]
        return [tuple(int(v) for v in kutu) for kutu in sonuc.boxes.xyxy.tolist()]


class YuzBulucu:
    def __init__(self, agirlik: Path = MODEL_KLASORU / "face_detection_yunet_2023mar.onnx"):
        # Dosya bellekten verilir: OpenCV, Windows'ta Türkçe karakterli yolları açamıyor.
        tampon = np.fromfile(agirlik, dtype=np.uint8)
        self._dedektor = cv2.FaceDetectorYN.create(
            "onnx", tampon, np.empty(0, np.uint8), (320, 320), 0.7
        )

    def bul(self, rgb: np.ndarray) -> list[Kutu]:
        yukseklik, genislik = rgb.shape[:2]
        oran = min(1.0, 1280 / max(yukseklik, genislik))
        kucuk = cv2.resize(rgb, None, fx=oran, fy=oran) if oran < 1 else rgb
        self._dedektor.setInputSize((kucuk.shape[1], kucuk.shape[0]))
        _, yuzler = self._dedektor.detect(cv2.cvtColor(kucuk, cv2.COLOR_RGB2BGR))
        kutular = []
        for x, y, w, h in ([] if yuzler is None else yuzler[:, :4] / oran):
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(genislik, int(x + w)), min(yukseklik, int(y + h))
            if x2 > x1 and y2 > y1:
                kutular.append((x1, y1, x2, y2))
        return kutular


class YasTahminci:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        self._islemci = AutoImageProcessor.from_pretrained(YAS_MODELI, revision=YAS_SURUMU)
        self._model = AutoModelForImageClassification.from_pretrained(
            YAS_MODELI, revision=YAS_SURUMU, use_safetensors=True
        ).to(self._cihaz).eval()

    @torch.inference_mode()
    def tahmin_et(self, rgb: np.ndarray, yuzler: list[Kutu]) -> list[YasTahmini]:
        if not yuzler:
            return []
        kirpmalar = [Image.fromarray(yuz_kirp(rgb, kutu)) for kutu in yuzler]
        girdi = self._islemci(images=kirpmalar, return_tensors="pt").to(self._cihaz)
        guvenler, siniflar = self._model(**girdi).logits.softmax(-1).max(-1)
        etiketler = self._model.config.id2label
        return [
            YasTahmini(kutu, etiketler[sinif].replace("more than 70", "70+"), guven)
            for kutu, sinif, guven in zip(yuzler, siniflar.tolist(), guvenler.tolist())
        ]
