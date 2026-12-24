"""Arayüzün kullandığı servis katmanı; analiz modüllerini bir araya getirir."""

import cv2
import numpy as np

from sahtecilik.servis.ai_modelleri import ModelSonucu, SahtecilikTespitci
from sahtecilik.servis.kisi_yas import KisiSayici, Kutu, YasTahmini, YasTahminci, YuzBulucu
from sahtecilik.servis.model_deposu import ModelDeposu

YESIL = (0, 170, 90)
TURUNCU = (240, 120, 0)


def sahtecilik_tahmini(rgb: np.ndarray, model_adi: str) -> ModelSonucu:
    tespitci = ModelDeposu().getir(model_adi, lambda: SahtecilikTespitci(model_adi))
    return tespitci.analiz_et(rgb)


def kisileri_bul(rgb: np.ndarray) -> list[Kutu]:
    return ModelDeposu().getir("kisi", KisiSayici).bul(rgb)


def yaslari_tahmin_et(rgb: np.ndarray) -> list[YasTahmini]:
    depo = ModelDeposu()
    yuzler = depo.getir("yuz", YuzBulucu).bul(rgb)
    return depo.getir("yas", YasTahminci).tahmin_et(rgb, yuzler) if yuzler else []


def kutulari_ciz(rgb: np.ndarray, kisiler: list[Kutu], yaslar: list[YasTahmini]) -> np.ndarray:
    """Kişileri yeşil, yüzleri turuncu ve numaralı kutularla işaretler."""
    cizim = rgb.copy()
    kalinlik = max(2, max(rgb.shape[:2]) // 400)
    for x1, y1, x2, y2 in kisiler:
        cv2.rectangle(cizim, (x1, y1), (x2, y2), YESIL, kalinlik)
    for sira, yas in enumerate(yaslar, 1):
        x1, y1, x2, y2 = yas.kutu
        cv2.rectangle(cizim, (x1, y1), (x2, y2), TURUNCU, kalinlik)
        cv2.putText(cizim, f"{sira}: {yas.aralik}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, kalinlik * 0.3, TURUNCU, kalinlik)
    return cizim
