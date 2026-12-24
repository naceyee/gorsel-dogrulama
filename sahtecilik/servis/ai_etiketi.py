"""User Story 4: dosya yapısında yapay zekâ üretim izlerinin aranması.

Yalnızca üst veriler okunur, C2PA imzası doğrulanmaz. İz bulunmaması görselin
gerçek olduğunu kanıtlamaz; üst veriler kolayca silinebilir.
"""

import io
import re
from dataclasses import dataclass, field

from PIL import ExifTags, Image

URETICILER = re.compile(
    r"midjourney|dall[-·. ]?e|stable[ -]?diffusion|comfyui|automatic1111|invokeai|"
    r"novelai|adobe firefly|openai|gpt-4o|gpt-image|google imagen|made with google ai|"
    r"leonardo\.ai|ideogram|black forest labs",
    re.IGNORECASE,
)
# IPTC dijital kaynak türleri: tamamen veya kısmen yapay zekâ ile üretilmiş içerik.
KAYNAK_TURU = re.compile(
    rb"(?:compositeWithTrainedAlgorithmicMedia|trainedAlgorithmicMedia)"
)
URETIM_ANAHTARLARI = {"parameters", "prompt", "workflow", "sd-metadata", "invokeai_metadata"}


@dataclass
class EtiketSonucu:
    ai_izleri: list[str] = field(default_factory=list)
    c2pa_var: bool = False
    ust_veri: dict[str, str] = field(default_factory=dict)

    @property
    def ai_etiketi_var(self) -> bool:
        return bool(self.ai_izleri)


def _metne_cevir(deger) -> str:
    if isinstance(deger, bytes):
        return deger.decode("utf-8", errors="ignore").replace("\x00", "").strip()
    return str(deger).strip()


def _ust_veriyi_oku(ham_veri: bytes) -> dict[str, str]:
    ust_veri = {}
    with Image.open(io.BytesIO(ham_veri)) as resim:
        for anahtar, deger in resim.info.items():
            if anahtar not in {"exif", "icc_profile"} and isinstance(deger, (str, bytes)):
                ust_veri[str(anahtar)] = _metne_cevir(deger)
        exif = resim.getexif()
        for kimlik, deger in {**exif, **exif.get_ifd(ExifTags.IFD.Exif)}.items():
            ust_veri[f"EXIF {ExifTags.TAGS.get(kimlik, kimlik)}"] = _metne_cevir(deger)
    return ust_veri


def ai_etiketi_ara(ham_veri: bytes) -> EtiketSonucu:
    sonuc = EtiketSonucu(ust_veri=_ust_veriyi_oku(ham_veri))
    for anahtar, deger in sonuc.ust_veri.items():
        if anahtar.lower() in URETIM_ANAHTARLARI:
            sonuc.ai_izleri.append(f"Üretim parametresi alanı: {anahtar}")
        eslesme = URETICILER.search(deger)
        if eslesme:
            sonuc.ai_izleri.append(f"{anahtar} alanında üretici adı: {eslesme.group()}")
    kaynak = KAYNAK_TURU.search(ham_veri)
    if kaynak:
        sonuc.ai_izleri.append(f"IPTC dijital kaynak türü: {kaynak.group().decode()}")
    # C2PA kameralarda da bulunur; tek başına yapay zekâ kanıtı sayılmaz.
    sonuc.c2pa_var = b"c2pa" in ham_veri and b"jumb" in ham_veri
    return sonuc
