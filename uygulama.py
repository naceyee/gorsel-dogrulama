"""Sunum katmanı. Çalıştırma: streamlit run uygulama.py"""

import streamlit as st

from sahtecilik.servis import analiz
from sahtecilik.servis.ai_etiketi import ai_etiketi_ara
from sahtecilik.servis.kopya_tasima import ALGORITMALAR, kopya_tasima_analizi
from sahtecilik.veri.gorsel_yukleyici import DESTEKLENEN_UZANTILAR, GorselHatasi, gorsel_yukle

MODEL_ETIKETLERI = {"xception": "Xception", "cnn_lstm": "CNN + LSTM"}


def kopya_sekmesi(gorsel):
    algoritma = st.selectbox("Algoritma", ALGORITMALAR)
    sonuc = kopya_tasima_analizi(gorsel.rgb, algoritma)
    if sonuc.supheli:
        st.warning("Kopyalanmış olabilecek bölgeler bulundu.")
    else:
        st.success("Kopyala-taşı izi bulunmadı.")
    sol, sag = st.columns(2)
    sol.metric("Anahtar nokta", sonuc.anahtar_nokta)
    sag.metric("Tutarlı eşleşme", sonuc.tutarli_eslesme)
    st.image(sonuc.isaretli_gorsel)
    st.caption("Tuğla, karo gibi tekrar eden desenler ve aynı yazı tipindeki harfler yanlış uyarı "
               "verebilir. Çizgilerin neyin üzerinde olduğuna bakın.")


def model_sekmesi(gorsel):
    for sutun, (ad, etiket) in zip(st.columns(2), MODEL_ETIKETLERI.items()):
        with sutun:
            try:
                sonuc = analiz.sahtecilik_tahmini(gorsel.rgb, ad)
            except FileNotFoundError:
                st.error(f"{etiket} modeli henüz eğitilmemiş.")
                continue
            st.metric(etiket, "Yapay zekâ üretimi" if sonuc.sahte else "Gerçek")
            st.progress(sonuc.sahte_olasiligi, f"Sahte skoru: %{sonuc.sahte_olasiligi * 100:.1f}")
    st.caption("Sonuçlar tahmindir, kesin kanıt değildir.")


def etiket_sekmesi(gorsel):
    sonuc = ai_etiketi_ara(gorsel.ham_veri)
    if sonuc.ai_etiketi_var:
        st.warning("Dosyada yapay zekâ izi bulundu.")
        for iz in sonuc.ai_izleri:
            st.write("•", iz[:300])
    else:
        st.info("Yapay zekâ etiketi bulunmadı. Bu, görselin gerçek olduğunu kanıtlamaz.")
    st.write("C2PA içerik kimliği:", "Var (imzası doğrulanmadı)" if sonuc.c2pa_var else "Yok")
    with st.expander("Tüm üst veriler"):
        if sonuc.ust_veri:
            st.table({anahtar: deger[:300] for anahtar, deger in sonuc.ust_veri.items()})
        else:
            st.write("Üst veri yok.")


def kisi_sekmesi(gorsel):
    kisiler = analiz.kisileri_bul(gorsel.rgb)
    yaslar = analiz.yaslari_tahmin_et(gorsel.rgb)
    sol, sag = st.columns(2)
    sol.metric("Kişi sayısı", len(kisiler))
    sag.metric("Yaşı tahmin edilen yüz", len(yaslar))
    st.image(analiz.kutulari_ciz(gorsel.rgb, kisiler, yaslar))
    for sira, yas in enumerate(yaslar, 1):
        st.write(f"**{sira}. yüz:** {yas.aralik} yaş (güven %{yas.guven * 100:.0f})")
    if not yaslar:
        st.info("Yaş tahmini için yeterince net bir yüz bulunamadı.")


SEKMELER = {
    "Kopyala-taşı": kopya_sekmesi,
    "Yapay zekâ tespiti": model_sekmesi,
    "AI etiketi": etiket_sekmesi,
    "Kişi ve yaş": kisi_sekmesi,
}


def main():
    st.set_page_config(page_title="Görsel Doğrulama", page_icon="🔍", layout="wide")
    st.title("Görsel Doğrulama ve Yaş Tahmini")
    dosya = st.file_uploader("Bir görsel seçin", type=DESTEKLENEN_UZANTILAR)
    if dosya is None:
        st.info("Başlamak için bir görsel yükleyin. Görseller bilgisayarınızdan dışarı gönderilmez.")
        return
    try:
        gorsel = gorsel_yukle(dosya.getvalue(), dosya.name)
    except GorselHatasi as hata:
        st.error(str(hata))
        return

    sol, sag = st.columns([1, 2], gap="large")
    with sol:
        st.image(gorsel.rgb)
        st.caption(f"{gorsel.format} · {gorsel.genislik}×{gorsel.yukseklik} · {gorsel.kare_sayisi} kare")
        if gorsel.kare_sayisi > 1:
            st.caption("Hareketli görselin yalnızca ilk karesi incelenir.")
    with sag:
        secim = st.radio("Analiz", list(SEKMELER), horizontal=True)
        with st.spinner("İnceleniyor..."):
            SEKMELER[secim](gorsel)


if __name__ == "__main__":
    main()
