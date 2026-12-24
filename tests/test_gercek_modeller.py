"""Eğitilmiş ağırlıklarla entegrasyon testleri; ağırlık yoksa atlanır."""

import numpy as np
import pytest
from PIL import Image

from sahtecilik.servis import analiz
from sahtecilik.servis.ai_modelleri import MODEL_ADLARI, MODEL_KLASORU

pytestmark = pytest.mark.skipif(
    not all((MODEL_KLASORU / ad).exists() for ad in
            ("yolov8n.pt", "face_detection_yunet_2023mar.onnx", "xception.pt", "cnn_lstm.pt")),
    reason="Model ağırlıkları bulunamadı",
)
YASLAR = {"0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"}


@pytest.fixture(scope="module")
def sokak():
    from ultralytics.utils import ASSETS

    return np.array(Image.open(ASSETS / "bus.jpg").convert("RGB"))


@pytest.mark.parametrize("model", MODEL_ADLARI)
def test_sahtecilik_modeli_skor_uretir(sokak, model):
    sonuc = analiz.sahtecilik_tahmini(sokak, model)
    assert sonuc.model == model and 0.0 <= sonuc.sahte_olasiligi <= 1.0


def test_sokak_gorselinde_kisiler_bulunur(sokak):
    # Görselde üç belirgin kişi ve kenarda kısmen görünen bir kişi var.
    assert len(analiz.kisileri_bul(sokak)) in (3, 4)


def test_bos_gorselde_kisi_ve_yuz_bulunmaz():
    bos = np.full((480, 640, 3), 200, np.uint8)
    assert analiz.kisileri_bul(bos) == [] and analiz.yaslari_tahmin_et(bos) == []


def test_yas_tahmini_gecerli_aralik_uretir(sokak):
    yaslar = analiz.yaslari_tahmin_et(sokak)
    assert yaslar
    assert all(y.aralik in YASLAR and 0 < y.guven <= 1 for y in yaslar)
