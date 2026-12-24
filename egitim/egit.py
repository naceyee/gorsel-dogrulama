"""Sahtecilik modellerini Tiny-GenImage alt kümesiyle eğitir ve ölçer.

Kullanım (proje klasöründen):
    python -m egitim.egit --hazirla
    python -m egitim.egit --model xception --epoch 5
    python -m egitim.egit --model cnn_lstm --epoch 20

En iyi epoch, eğitim parçalarından ayrılan doğrulama kümesiyle seçilir. Test kümesi
veri setinin ayrı "validation" parçasıdır ve yalnızca en sonda bir kez kullanılır.
"""

import argparse
import copy
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn

from sahtecilik.servis.ai_modelleri import (
    GIRDI_BOYUTU, KAYIT_BOYUTU, MODEL_ADLARI, MODEL_KLASORU, model_olustur, normallestir,
    on_isle, orta_kirp,
)

VERI = Path(__file__).resolve().parents[1] / "veri_seti" / "tiny_genimage"
URETICILER = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
TOHUM = 42


def _coz(oge):
    veri, kalite = oge
    return on_isle(Image.open(io.BytesIO(veri)), int(kalite))


def hazirla():
    rng = np.random.default_rng(TOHUM)
    for bolum, desen in (("egitim", "train-*.parquet"), ("test", "validation-*.parquet")):
        gorseller, etiketler, ureticiler = [], [], []
        with ThreadPoolExecutor(8) as havuz:
            for dosya in sorted(VERI.glob(desen)):
                for parca in pq.ParquetFile(dosya).iter_batches(batch_size=500):
                    satirlar = parca.to_pydict()
                    veriler = [g["bytes"] for g in satirlar["image"]]
                    kaliteler = rng.integers(75, 96, len(veriler))
                    gorseller.append(np.stack(list(havuz.map(_coz, zip(veriler, kaliteler)))))
                    etiketler += satirlar["label"]
                    ureticiler += satirlar["generator"]
        x = np.concatenate(gorseller)
        np.save(VERI / f"{bolum}_x.npy", x)
        np.save(VERI / f"{bolum}_y.npy", np.array(etiketler, dtype=np.int64))
        np.save(VERI / f"{bolum}_u.npy", np.array(ureticiler, dtype=np.int64))
        print(bolum, x.shape, "gerçek/sahte:", np.bincount(etiketler).tolist(), flush=True)


def _yukle(bolum):
    return [torch.from_numpy(np.load(VERI / f"{bolum}_{ek}.npy")) for ek in "xyu"]


def _egitim_yigini(yigin):
    """Rastgele kırpma ve yatay çevirme uygular."""
    y, x = torch.randint(0, KAYIT_BOYUTU - GIRDI_BOYUTU + 1, (2,)).tolist()
    yigin = yigin[:, y:y + GIRDI_BOYUTU, x:x + GIRDI_BOYUTU]
    return yigin.flip(2) if torch.rand(1).item() < 0.5 else yigin


@torch.inference_mode()
def _olasiliklar(model, x, cihaz):
    model.eval()
    parcalar = []
    for yigin in x.split(64):
        with torch.autocast(cihaz, enabled=cihaz == "cuda"):
            parcalar.append(model(normallestir(orta_kirp(yigin.to(cihaz)))).float().sigmoid().cpu())
    return torch.cat(parcalar).squeeze(1).numpy()


def egit(ad, epoch_sayisi, yigin_boyutu):
    torch.manual_seed(TOHUM)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, _ = _yukle("egitim")
    sira = torch.randperm(len(x))
    ayrilan = len(x) // 10
    dogrulama, egitim = sira[:ayrilan], sira[ayrilan:]
    dogrulama_x, dogrulama_y = x[dogrulama], y[dogrulama].numpy()

    model = model_olustur(ad, on_egitimli=True).to(cihaz)
    hiz = 2e-4 if ad == "xception" else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=hiz, weight_decay=1e-2)
    adim = -(-len(egitim) // yigin_boyutu)
    planlayici = torch.optim.lr_scheduler.OneCycleLR(optimizer, hiz, total_steps=adim * epoch_sayisi)
    olcekleyici = torch.amp.GradScaler(cihaz, enabled=cihaz == "cuda")
    kayip_fn = nn.BCEWithLogitsLoss()

    en_iyi, en_iyi_agirlik, gecmis = -1.0, None, []
    for epoch in range(1, epoch_sayisi + 1):
        model.train()
        toplam = 0.0
        for idx in egitim[torch.randperm(len(egitim))].split(yigin_boyutu):
            girdi = normallestir(_egitim_yigini(x[idx].to(cihaz)))
            hedef = y[idx].float().unsqueeze(1).to(cihaz)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(cihaz, enabled=cihaz == "cuda"):
                kayip = kayip_fn(model(girdi), hedef)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(optimizer)
            olcekleyici.update()
            planlayici.step()
            toplam += kayip.item() * len(idx)
        auc = float(roc_auc_score(dogrulama_y, _olasiliklar(model, dogrulama_x, cihaz)))
        gecmis.append({"epoch": epoch, "kayip": toplam / len(egitim), "dogrulama_auc": auc})
        print(ad, gecmis[-1], flush=True)
        if auc > en_iyi:
            en_iyi, en_iyi_agirlik = auc, copy.deepcopy(model.state_dict())

    model.load_state_dict(en_iyi_agirlik)
    MODEL_KLASORU.mkdir(exist_ok=True)
    torch.save({k: v.cpu() for k, v in en_iyi_agirlik.items()}, MODEL_KLASORU / f"{ad}.pt")

    test_x, test_y, test_u = _yukle("test")
    olasilik, test_y, test_u = _olasiliklar(model, test_x, cihaz), test_y.numpy(), test_u.numpy()
    tahmin = (olasilik >= 0.5).astype(int)
    sonuc = {
        "model": ad,
        "egitim_gorseli": len(egitim),
        "dogrulama_gorseli": len(dogrulama),
        "test_gorseli": len(test_y),
        "dogruluk": float(accuracy_score(test_y, tahmin)),
        "f1": float(f1_score(test_y, tahmin)),
        "auc": float(roc_auc_score(test_y, olasilik)),
        "karisiklik_matrisi": confusion_matrix(test_y, tahmin).tolist(),
        "uretici_bazinda_dogruluk": {
            URETICILER[u]: float((tahmin == test_y)[test_u == u].mean()) for u in np.unique(test_u)
        },
        "gecmis": gecmis,
    }
    hedef_klasor = Path(__file__).parent / "sonuclar"
    hedef_klasor.mkdir(exist_ok=True)
    (hedef_klasor / f"{ad}.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(sonuc, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    ayristirici = argparse.ArgumentParser(description=__doc__)
    ayristirici.add_argument("--hazirla", action="store_true")
    ayristirici.add_argument("--model", choices=MODEL_ADLARI)
    ayristirici.add_argument("--epoch", type=int, default=5)
    ayristirici.add_argument("--yigin", type=int, default=32)
    secim = ayristirici.parse_args()
    if secim.hazirla:
        hazirla()
    if secim.model:
        egit(secim.model, secim.epoch, secim.yigin)
