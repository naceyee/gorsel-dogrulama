"""User Story 1: farklı formatlardaki görsellerin doğrulanıp sisteme alınması."""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DESTEKLENEN_FORMATLAR = {"JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF"}
DESTEKLENEN_UZANTILAR = ["jpg", "jpeg", "png", "gif", "bmp", "webp", "tif", "tiff"]
AZAMI_BOYUT = 20 * 1024 * 1024
AZAMI_PIKSEL = 50_000_000


class GorselHatasi(ValueError):
    """Dosya geçerli ve desteklenen bir görsel olmadığında fırlatılır."""


@dataclass(frozen=True)
class Gorsel:
    ad: str
    format: str
    ham_veri: bytes
    rgb: np.ndarray
    kare_sayisi: int

    @property
    def genislik(self) -> int:
        return self.rgb.shape[1]

    @property
    def yukseklik(self) -> int:
        return self.rgb.shape[0]


def gorsel_yukle(ham_veri: bytes, ad: str = "gorsel") -> Gorsel:
    """Biçimi uzantıdan değil içerikten belirler; GIF'lerde ilk kareyi kullanır."""
    if not ham_veri:
        raise GorselHatasi("Dosya boş.")
    if len(ham_veri) > AZAMI_BOYUT:
        raise GorselHatasi("Dosya 20 MB sınırını aşıyor.")
    try:
        with Image.open(io.BytesIO(ham_veri)) as resim:
            bicim = resim.format or ""
            if bicim not in DESTEKLENEN_FORMATLAR:
                raise GorselHatasi(f"Desteklenmeyen format: {bicim or 'bilinmiyor'}")
            if resim.width * resim.height > AZAMI_PIKSEL:
                raise GorselHatasi("Görselin çözünürlüğü çok yüksek.")
            kare_sayisi = getattr(resim, "n_frames", 1)
            resim.seek(0)
            rgb = np.array(ImageOps.exif_transpose(resim).convert("RGB"))
    except GorselHatasi:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as hata:
        raise GorselHatasi("Dosya okunamadı veya bozuk.") from hata
    return Gorsel(ad, bicim, ham_veri, rgb, kare_sayisi)
