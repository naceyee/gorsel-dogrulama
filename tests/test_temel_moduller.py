"""User Story 1, 2 ve 4 için white box testler."""

import io

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from sahtecilik.servis.ai_etiketi import ai_etiketi_ara
from sahtecilik.servis.kopya_tasima import ALGORITMALAR, kopya_tasima_analizi
from sahtecilik.veri import gorsel_yukleyici
from sahtecilik.veri.gorsel_yukleyici import GorselHatasi, gorsel_yukle


def _kodla(resim, bicim, **secenekler):
    tampon = io.BytesIO()
    resim.save(tampon, format=bicim, **secenekler)
    return tampon.getvalue()


def _dokulu_gorsel(tohum=7):
    kucuk = np.random.default_rng(tohum).integers(0, 256, (100, 150, 3), dtype=np.uint8)
    return np.array(Image.fromarray(kucuk).resize((600, 400), Image.Resampling.BICUBIC))


@pytest.mark.parametrize("bicim", ["JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF"])
def test_desteklenen_formatlar_yuklenir(bicim):
    gorsel = gorsel_yukle(_kodla(Image.new("RGB", (40, 30), "red"), bicim))
    assert (gorsel.format, gorsel.genislik, gorsel.yukseklik) == (bicim, 40, 30)


def test_hareketli_gif_kare_sayisi_ve_ilk_kare():
    kareler = [Image.new("RGB", (20, 20), renk) for renk in ("red", "blue")]
    veri = _kodla(kareler[0], "GIF", save_all=True, append_images=kareler[1:])
    gorsel = gorsel_yukle(veri)
    assert gorsel.kare_sayisi == 2
    assert gorsel.rgb[0, 0, 0] > 200 and gorsel.rgb[0, 0, 2] < 50


@pytest.mark.parametrize("veri", [b"", b"bu bir gorsel degil"])
def test_gecersiz_dosya_reddedilir(veri):
    with pytest.raises(GorselHatasi):
        gorsel_yukle(veri)


def test_yarim_kalmis_dosya_reddedilir():
    veri = _kodla(Image.fromarray(_dokulu_gorsel()), "JPEG")
    with pytest.raises(GorselHatasi):
        gorsel_yukle(veri[: len(veri) // 2])


def test_boyut_siniri(monkeypatch):
    monkeypatch.setattr(gorsel_yukleyici, "AZAMI_BOYUT", 10)
    with pytest.raises(GorselHatasi, match="20 MB"):
        gorsel_yukle(b"x" * 11)


@pytest.mark.parametrize("algoritma", ALGORITMALAR)
def test_kopyalanan_bolge_bulunur_orijinal_temiz_kalir(algoritma):
    orijinal = _dokulu_gorsel()
    sahte = orijinal.copy()
    sahte[220:370, 400:550] = orijinal[30:180, 40:190]
    assert not kopya_tasima_analizi(orijinal, algoritma).supheli
    assert kopya_tasima_analizi(sahte, algoritma).supheli


def test_duz_gorselde_nokta_bulunmaz():
    sonuc = kopya_tasima_analizi(np.full((100, 100, 3), 128, np.uint8))
    assert not sonuc.supheli and sonuc.tutarli_eslesme == 0


def test_bilinmeyen_algoritma():
    with pytest.raises(ValueError):
        kopya_tasima_analizi(_dokulu_gorsel(), "YOK")


def test_etiketsiz_gorselde_iz_yok():
    assert not ai_etiketi_ara(_kodla(Image.new("RGB", (10, 10)), "PNG")).ai_etiketi_var


def test_png_uretim_parametresi_bulunur():
    bilgi = PngImagePlugin.PngInfo()
    bilgi.add_text("parameters", "a cat, Steps: 20, Sampler: Euler")
    assert ai_etiketi_ara(_kodla(Image.new("RGB", (10, 10)), "PNG", pnginfo=bilgi)).ai_etiketi_var


def test_exif_uretici_adi_bulunur():
    exif = Image.Exif()
    exif[0x0131] = "Midjourney v6"
    assert ai_etiketi_ara(_kodla(Image.new("RGB", (10, 10)), "JPEG", exif=exif)).ai_etiketi_var


def test_c2pa_tek_basina_ai_kaniti_degildir():
    veri = _kodla(Image.new("RGB", (10, 10)), "JPEG") + b"jumb....c2pa"
    sonuc = ai_etiketi_ara(veri)
    assert sonuc.c2pa_var and not sonuc.ai_etiketi_var
