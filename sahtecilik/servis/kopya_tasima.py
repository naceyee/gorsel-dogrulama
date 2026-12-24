"""User Story 2: anahtar nokta eşleştirme ile kopyala-taşı sahteciliği tespiti.

Görselin anahtar noktaları kendi içinde eşleştirilir. Birbirinden uzak iki bölge
aynı geometrik dönüşümle çok sayıda noktada eşleşiyorsa bölge kopyalanmış olabilir.
Doğal tekrar eden desenler (tuğla, karo vb.) yanlış alarm üretebilir.
"""

from dataclasses import dataclass

import cv2
import numpy as np

ALGORITMALAR = ("SIFT", "AKAZE", "ORB")
AZAMI_KENAR = 1200
EN_AZ_MESAFE = 40.0
EN_AZ_ESLESME = 12
ORAN_ESIGI = 0.6


@dataclass(frozen=True)
class KopyaTasimaSonucu:
    algoritma: str
    anahtar_nokta: int
    tutarli_eslesme: int
    supheli: bool
    isaretli_gorsel: np.ndarray


def _dedektor_olustur(algoritma: str):
    if algoritma == "SIFT":
        return cv2.SIFT_create(nfeatures=5000), cv2.NORM_L2
    if algoritma == "AKAZE":
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    if algoritma == "ORB":
        return cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING
    raise ValueError(f"Bilinmeyen algoritma: {algoritma}")


def _kucult(rgb: np.ndarray) -> np.ndarray:
    oran = AZAMI_KENAR / max(rgb.shape[:2])
    if oran >= 1:
        return rgb.copy()
    return cv2.resize(rgb, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)


def _eslesmeleri_bul(noktalar, tanimlayicilar, norm) -> list[tuple]:
    """Her noktanın kendisi dışındaki en yakın iki komşusuna oran testi uygular."""
    ciftler = set()
    for komsular in cv2.BFMatcher(norm).knnMatch(tanimlayicilar, tanimlayicilar, k=3):
        adaylar = [k for k in komsular if k.queryIdx != k.trainIdx]
        if len(adaylar) < 2 or adaylar[0].distance >= ORAN_ESIGI * adaylar[1].distance:
            continue
        a, b = sorted((adaylar[0].queryIdx, adaylar[0].trainIdx))
        p, q = noktalar[a].pt, noktalar[b].pt
        if np.hypot(p[0] - q[0], p[1] - q[1]) >= EN_AZ_MESAFE:
            # Çiftin yönü sabitlenir; böylece hepsi aynı dönüşümü tarif eder.
            ciftler.add((p, q) if p <= q else (q, p))
    return sorted(ciftler)


def kopya_tasima_analizi(rgb: np.ndarray, algoritma: str = "SIFT") -> KopyaTasimaSonucu:
    dedektor, norm = _dedektor_olustur(algoritma)
    cizim = _kucult(rgb)
    gri = cv2.cvtColor(cizim, cv2.COLOR_RGB2GRAY)
    noktalar, tanimlayicilar = dedektor.detectAndCompute(gri, None)
    if tanimlayicilar is None or len(noktalar) < 3:
        return KopyaTasimaSonucu(algoritma, len(noktalar), 0, False, cizim)

    ciftler = _eslesmeleri_bul(noktalar, tanimlayicilar, norm)
    tutarli = []
    if len(ciftler) >= 3:
        kaynak = np.float32([c[0] for c in ciftler])
        hedef = np.float32([c[1] for c in ciftler])
        _, maske = cv2.estimateAffinePartial2D(
            kaynak, hedef, method=cv2.RANSAC, ransacReprojThreshold=4.0
        )
        if maske is not None:
            tutarli = [c for c, uygun in zip(ciftler, maske.ravel()) if uygun]

    for p, q in tutarli:
        p, q = tuple(map(int, p)), tuple(map(int, q))
        cv2.line(cizim, p, q, (255, 60, 60), 1, cv2.LINE_AA)
        cv2.circle(cizim, p, 4, (0, 200, 0), -1)
        cv2.circle(cizim, q, 4, (0, 120, 255), -1)
    return KopyaTasimaSonucu(
        algoritma, len(noktalar), len(tutarli), len(tutarli) >= EN_AZ_ESLESME, cizim
    )
