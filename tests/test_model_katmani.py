"""User Story 3, 5 ve 6 için, eğitilmiş ağırlık gerektirmeyen white box testler."""

import numpy as np
import pytest
import torch
from PIL import Image

from sahtecilik.servis import ai_modelleri, analiz
from sahtecilik.servis.ai_modelleri import ModelSonucu, SahtecilikTespitci, on_isle, orta_kirp
from sahtecilik.servis.kisi_yas import YasTahmini, yuz_kirp
from sahtecilik.servis.model_deposu import ModelDeposu


@pytest.fixture
def bos_depo(monkeypatch):
    depo = ModelDeposu()
    monkeypatch.setattr(depo, "_modeller", {})
    return depo


def test_depo_singletondir_ve_modeli_bir_kez_yukler(bos_depo):
    cagrilar = []

    def olustur():
        cagrilar.append(1)
        return object()

    ilk = bos_depo.getir("m", olustur)
    assert ModelDeposu() is bos_depo
    assert ModelDeposu().getir("m", olustur) is ilk
    assert len(cagrilar) == 1


@pytest.mark.parametrize("boyut", [(400, 300), (100, 500), (128, 128)])
def test_on_isleme_sabit_boyut_uretir(boyut):
    sonuc = on_isle(Image.new("RGB", boyut, "blue"))
    assert sonuc.shape == (256, 256, 3) and sonuc.dtype == np.uint8


def test_orta_kirpma_boyutu():
    assert orta_kirp(torch.zeros(2, 256, 256, 3)).shape == (2, 224, 224, 3)


@pytest.mark.parametrize("olasilik, beklenen", [(0.49, False), (0.5, True), (0.9, True)])
def test_karar_esigi(olasilik, beklenen):
    assert ModelSonucu("m", olasilik).sahte is beklenen


def test_cnn_lstm_kaydedilip_yuklenir(tmp_path):
    model = ai_modelleri.model_olustur("cnn_lstm")
    torch.save(model.state_dict(), tmp_path / "cnn_lstm.pt")
    sonuc = SahtecilikTespitci("cnn_lstm", tmp_path).analiz_et(np.zeros((300, 200, 3), np.uint8))
    assert 0.0 <= sonuc.sahte_olasiligi <= 1.0


def test_bilinmeyen_model_reddedilir():
    with pytest.raises(ValueError):
        ai_modelleri.model_olustur("yok")


def test_yuz_kirpma_gorsel_sinirini_asmaz():
    assert yuz_kirp(np.zeros((100, 100, 3), np.uint8), (0, 0, 40, 40)).shape == (50, 50, 3)


def test_yuz_yoksa_yas_modeli_yuklenmez(bos_depo):
    class BosBulucu:
        def bul(self, rgb):
            return []

    bos_depo.getir("yuz", BosBulucu)
    assert analiz.yaslari_tahmin_et(np.zeros((10, 10, 3), np.uint8)) == []
    assert "yas" not in bos_depo._modeller


def test_kutu_cizimi_orijinali_degistirmez():
    rgb = np.zeros((100, 100, 3), np.uint8)
    cizim = analiz.kutulari_ciz(rgb, [(5, 5, 90, 90)], [YasTahmini((20, 20, 50, 50), "20-29", 0.8)])
    assert cizim.any() and not rgb.any()
