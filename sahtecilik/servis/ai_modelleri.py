"""User Story 3: iki derin öğrenme modeliyle yapay zekâ üretimi görsel tespiti."""

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch import nn

MODEL_KLASORU = Path(__file__).resolve().parents[2] / "modeller"
MODEL_ADLARI = ("xception", "cnn_lstm")
KAYIT_BOYUTU = 256
GIRDI_BOYUTU = 224


@dataclass(frozen=True)
class ModelSonucu:
    model: str
    sahte_olasiligi: float

    @property
    def sahte(self) -> bool:
        return self.sahte_olasiligi >= 0.5


class CnnLstm(nn.Module):
    """CNN özellik haritasının satırlarını sıralı veri olarak LSTM'e verir."""

    def __init__(self):
        super().__init__()
        katmanlar, giris = [], 3
        for cikis in (32, 64, 128, 256):
            katmanlar += [
                nn.Conv2d(giris, cikis, 3, padding=1, bias=False),
                nn.BatchNorm2d(cikis),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            giris = cikis
        self.cnn = nn.Sequential(*katmanlar)
        self.lstm = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.cikis = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        satirlar = self.cnn(x).mean(dim=3).transpose(1, 2)
        return self.cikis(self.lstm(satirlar)[0].mean(dim=1))


def model_olustur(ad: str, on_egitimli: bool = False) -> nn.Module:
    if ad == "xception":
        return timm.create_model("xception41.tf_in1k", pretrained=on_egitimli, num_classes=1)
    if ad == "cnn_lstm":
        return CnnLstm()
    raise ValueError(f"Bilinmeyen model: {ad}")


def on_isle(resim: Image.Image, kalite: int = 90) -> np.ndarray:
    """Tüm görselleri aynı kare boyuta ve JPEG biçimine getirir.

    Veri setinde gerçekler JPEG, sahteler PNG olduğundan bu adım modelin
    sahtecilik yerine dosya biçimini öğrenmesini zorlaştırır.
    """
    resim = resim.convert("RGB")
    kenar = min(resim.size)
    sol, ust = (resim.width - kenar) // 2, (resim.height - kenar) // 2
    resim = resim.crop((sol, ust, sol + kenar, ust + kenar))
    resim = resim.resize((KAYIT_BOYUTU, KAYIT_BOYUTU), Image.Resampling.BICUBIC)
    tampon = io.BytesIO()
    resim.save(tampon, "JPEG", quality=kalite)
    return np.array(Image.open(tampon))


def normallestir(yigin: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) uint8 yığınını [-1, 1] aralığında (N, 3, H, W) yapar."""
    return yigin.permute(0, 3, 1, 2).float().div(127.5).sub(1)


def orta_kirp(yigin: torch.Tensor) -> torch.Tensor:
    pay = (KAYIT_BOYUTU - GIRDI_BOYUTU) // 2
    return yigin[:, pay:pay + GIRDI_BOYUTU, pay:pay + GIRDI_BOYUTU]


class SahtecilikTespitci:
    def __init__(self, ad: str, klasor: Path = MODEL_KLASORU):
        self.ad = ad
        self._cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = model_olustur(ad)
        agirlik = torch.load(klasor / f"{ad}.pt", map_location="cpu", weights_only=True)
        self._model.load_state_dict(agirlik)
        self._model.to(self._cihaz).eval()

    @torch.inference_mode()
    def analiz_et(self, rgb: np.ndarray) -> ModelSonucu:
        yigin = torch.from_numpy(on_isle(Image.fromarray(rgb)))[None].to(self._cihaz)
        logit = self._model(normallestir(orta_kirp(yigin)))
        return ModelSonucu(self.ad, float(logit.sigmoid().item()))
