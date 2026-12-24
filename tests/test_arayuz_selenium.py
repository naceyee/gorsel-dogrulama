"""Arayüzün gerçek tarayıcıda (Chrome) uçtan uca Selenium testleri."""

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

KOK = Path(__file__).resolve().parents[1]
BEKLEME = 60


@pytest.fixture(scope="module")
def adres():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    surec = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "uygulama.py", "--server.headless=true",
         "--server.address=127.0.0.1", f"--server.port={port}",
         "--browser.gatherUsageStats=false"],
        cwd=KOK, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        bitis = time.monotonic() + BEKLEME
        while True:
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=2).close()
                break
            except OSError:
                if surec.poll() is not None or time.monotonic() > bitis:
                    pytest.fail("Streamlit başlatılamadı.")
                time.sleep(0.5)
        yield url
    finally:
        surec.terminate()
        surec.wait(timeout=15)


@pytest.fixture
def tarayici(adres):
    secenekler = webdriver.ChromeOptions()
    secenekler.add_argument("--headless=new")
    secenekler.add_argument("--window-size=1400,1000")
    surucu = webdriver.Chrome(options=secenekler)
    try:
        surucu.get(adres)
        yield surucu
    finally:
        surucu.quit()


def _metni_bekle(tarayici, metin):
    WebDriverWait(tarayici, BEKLEME).until(
        lambda t: metin in t.find_element(By.TAG_NAME, "body").text, f"Bulunamadı: {metin}"
    )


def _dosya_yukle(tarayici, yol):
    giris = WebDriverWait(tarayici, BEKLEME).until(
        lambda t: t.find_element(By.CSS_SELECTOR, "input[type='file']")
    )
    giris.send_keys(str(yol))


def _analiz_sec(tarayici, ad):
    secenek = WebDriverWait(tarayici, BEKLEME).until(
        lambda t: t.find_element(By.XPATH, f"//label[.//p[normalize-space()='{ad}']]")
    )
    secenek.click()


def test_acilis_sayfasi(tarayici):
    _metni_bekle(tarayici, "Görsel Doğrulama ve Yaş Tahmini")
    _metni_bekle(tarayici, "Başlamak için bir görsel yükleyin")


def test_kopyala_tasi_uyarisi(tarayici, tmp_path):
    kucuk = np.random.default_rng(7).integers(0, 256, (100, 150, 3), dtype=np.uint8)
    rgb = np.array(Image.fromarray(kucuk).resize((600, 400), Image.Resampling.BICUBIC))
    rgb[220:370, 400:550] = rgb[30:180, 40:190].copy()
    Image.fromarray(rgb).save(tmp_path / "sahte.png")
    _dosya_yukle(tarayici, tmp_path / "sahte.png")
    _metni_bekle(tarayici, "Kopyalanmış olabilecek bölgeler bulundu")


def test_ai_etiketi_gosterilir(tarayici, tmp_path):
    bilgi = PngImagePlugin.PngInfo()
    bilgi.add_text("parameters", "a cat, Steps: 20")
    Image.new("RGB", (200, 200), "green").save(tmp_path / "etiketli.png", pnginfo=bilgi)
    _dosya_yukle(tarayici, tmp_path / "etiketli.png")
    _analiz_sec(tarayici, "AI etiketi")
    _metni_bekle(tarayici, "Dosyada yapay zekâ izi bulundu")


def test_bozuk_dosya_hatasi(tarayici, tmp_path):
    (tmp_path / "bozuk.jpg").write_bytes(b"gorsel degil")
    _dosya_yukle(tarayici, tmp_path / "bozuk.jpg")
    _metni_bekle(tarayici, "Dosya okunamadı veya bozuk")
