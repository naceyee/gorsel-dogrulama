"""STD test dokümanını ve yazılım şartnamesini üretir.

Test durumları JUnit XML çıktılarından, model sonuçları egitim/sonuclar'dan okunur:
    python araclar/dokuman_uret.py birim.xml arayuz.xml
"""

import json
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "dokumanlar"
PROJE = "Görüntü İşleme ile Yaş Tahmini ve Görsel Doğrulama"
YZ_NOTU = ("Bu projenin kodlama, test ve dokümantasyon aşamalarında yapay zekâ aracı "
           "Claude Code'dan yararlanılmıştır.")

# No, başlık, gereksinim, ön koşul, adımlar, beklenen sonuç, otomatik test adı
TEST_DURUMLARI = [
    ("TC-01", "Desteklenen formatların yüklenmesi", "US-1", "Yok",
     "JPEG, PNG, GIF, BMP, WEBP ve TIFF dosyalarını ayrı ayrı yükle.",
     "Her dosya açılır; format ve boyut doğru okunur.", "test_desteklenen_formatlar_yuklenir"),
    ("TC-02", "Bozuk dosyanın reddedilmesi", "US-1", "Uygulama açık",
     "İçeriği görsel olmayan bir .jpg dosyası yükle.",
     "'Dosya okunamadı veya bozuk' mesajı görünür, uygulama çökmez.", "test_bozuk_dosya_hatasi"),
    ("TC-03", "Kopyala-taşı sahteciliğinin bulunması", "US-2", "Yok",
     "Bir bölgesi kopyalanmış görseli ve orijinalini SIFT, AKAZE ve ORB ile incele.",
     "Kopyalı görsel şüpheli, orijinal görsel temiz bulunur.",
     "test_kopyalanan_bolge_bulunur_orijinal_temiz_kalir"),
    ("TC-04", "Kopyala-taşı uyarısının arayüzde gösterilmesi", "US-2", "Uygulama açık",
     "Bir bölgesi kopyalanmış görseli tarayıcıdan yükle.",
     "'Kopyalanmış olabilecek bölgeler bulundu' uyarısı görünür.", "test_kopyala_tasi_uyarisi"),
    ("TC-05", "İki yapay zekâ modelinin skor üretmesi", "US-3", "Modeller eğitilmiş",
     "Aynı görseli Xception ve CNN+LSTM ile incele.",
     "Her model 0 ile 1 arasında bir sahte skoru üretir.", "test_sahtecilik_modeli_skor_uretir"),
    ("TC-06", "Yapay zekâ etiketinin bulunması", "US-4", "Uygulama açık",
     "Üretim parametresi içeren PNG dosyasını yükle, 'AI etiketi' analizini seç.",
     "'Dosyada yapay zekâ izi bulundu' uyarısı görünür.", "test_ai_etiketi_gosterilir"),
    ("TC-07", "Etiketsiz görselde yanlış alarm verilmemesi", "US-4", "Yok",
     "Üst verisi olmayan PNG dosyasını incele.", "Yapay zekâ izi bulunmaz.",
     "test_etiketsiz_gorselde_iz_yok"),
    ("TC-08", "Kişilerin sayılması", "US-5", "YOLOv8 ağırlığı hazır",
     "Üç belirgin ve bir kısmen görünen kişi içeren sokak görselini incele.",
     "3 veya 4 kişi bulunur.", "test_sokak_gorselinde_kisiler_bulunur"),
    ("TC-09", "İnsansız görselde kişi bulunmaması", "US-5, US-6", "Modeller hazır",
     "Düz renkli bir görseli incele.", "Kişi ve yüz sayısı 0 olur.",
     "test_bos_gorselde_kisi_ve_yuz_bulunmaz"),
    ("TC-10", "Yaş aralığı tahmini", "US-6", "Yaş modeli hazır",
     "Yüzleri görünen sokak görselini incele.",
     "Bulunan her yüz için geçerli bir yaş aralığı ve güven değeri üretilir.",
     "test_yas_tahmini_gecerli_aralik_uretir"),
]


def test_sonuclari(dosyalar):
    """Her test fonksiyonu için (geçen, toplam) sayısını döndürür."""
    sonuclar = {}
    for dosya in dosyalar:
        for durum in ET.parse(dosya).getroot().iter("testcase"):
            ad = durum.get("name").split("[")[0]
            gecti = not any(durum.find(e) is not None for e in ("failure", "error", "skipped"))
            onceki = sonuclar.get(ad, (0, 0))
            sonuclar[ad] = (onceki[0] + gecti, onceki[1] + 1)
    return sonuclar


def durum_metni(sonuclar, ad):
    if ad not in sonuclar:
        return "Çalıştırılmadı"
    gecen, toplam = sonuclar[ad]
    return f"{'Geçti' if gecen == toplam else 'Kaldı'} ({gecen}/{toplam})"


def yuzde(deger):
    return f"%{deger * 100:.1f}".replace(".", ",")


def ondalik(deger):
    return f"{deger:.3f}".replace(".", ",")


def yeni_belge(baslik):
    belge = Document()
    belge.styles["Normal"].font.name = "Calibri"
    belge.styles["Normal"].font.size = Pt(11)
    for bolum in belge.sections:
        bolum.left_margin = bolum.right_margin = Cm(2.2)
    for metin, boyut in ((PROJE, 22), (baslik, 16)):
        p = belge.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(90 if boyut == 22 else 12)
        yazi = p.add_run(metin)
        yazi.bold, yazi.font.size = True, Pt(boyut)
    bilgi = belge.add_paragraph(
        "\n\nHazırlayan: Naciye Kaya\nÖğrenci No: 232803007\nBölüm: Yazılım Mühendisliği\n"
        f"Ders: Yazılım Sınama\nTarih: {date.today():%d.%m.%Y}")
    bilgi.alignment = WD_ALIGN_PARAGRAPH.CENTER
    belge.add_page_break()
    return belge


def tablo(belge, basliklar, satirlar):
    t = belge.add_table(rows=1, cols=len(basliklar), style="Light Grid Accent 1")
    for hucre, metin in zip(t.rows[0].cells, basliklar):
        hucre.text = metin
    for satir in satirlar:
        for hucre, metin in zip(t.add_row().cells, satir):
            hucre.text = str(metin)
    belge.add_paragraph()


def maddeler(belge, ogeler):
    for oge in ogeler:
        belge.add_paragraph(oge, style="List Bullet")


def ekran(belge, dosya, aciklama):
    belge.add_picture(str(CIKTI / "ekranlar" / dosya), width=Cm(15))
    belge.paragraphs[-1].paragraph_format.keep_with_next = True
    p = belge.add_paragraph(aciklama, style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def std_uret(sonuclar, modeller):
    belge = yeni_belge("Yazılım Test Tanımı Dokümanı (STD)")
    belge.add_heading("1. Amaç ve Kapsam", 1)
    belge.add_paragraph(
        "Bu doküman, uygulamanın altı kullanıcı hikâyesini doğrulayan test durumlarını, test "
        "ortamını ve elde edilen sonuçları tanımlar.")
    belge.add_heading("2. Test Ortamı", 1)
    maddeler(belge, [
        "Windows 11, Python 3.11, NVIDIA RTX 4060 Laptop GPU",
        "Birim ve entegrasyon testleri: pytest", "Arayüz testleri: Selenium ve Google Chrome",
        "Statik kod analizi: SonarQube Community"])
    belge.add_heading("3. Test Yaklaşımı", 1)
    maddeler(belge, [
        "White box: Fonksiyonlar iç yapıları bilinerek; karar eşikleri, hata dalları ve Singleton "
        "davranışı dahil pytest ile sınanır.",
        "Entegrasyon: Eğitilmiş modeller gerçek ağırlıklarıyla çalıştırılır.",
        "Arayüz: Uygulama gerçek tarayıcıda uçtan uca denenir."])
    belge.add_heading("4. Test Durumları", 1)
    for no, baslik, gereksinim, on_kosul, adimlar, beklenen, ad in TEST_DURUMLARI:
        belge.add_heading(f"{no}: {baslik}", 2)
        tablo(belge, ["Alan", "Açıklama"], [
            ("Gereksinim", gereksinim), ("Ön koşul", on_kosul), ("Adımlar", adimlar),
            ("Beklenen sonuç", beklenen), ("Otomatik test", ad),
            ("Durum", durum_metni(sonuclar, ad))])
    belge.add_heading("5. Sonuç Özeti", 1)
    gecen = sum(g for g, _ in sonuclar.values())
    toplam = sum(t for _, t in sonuclar.values())
    belge.add_paragraph(
        f"Yukarıdaki test durumlarını da içeren otomatik test paketinde {toplam} testin {gecen} "
        "tanesi geçmiştir. Parantez içindeki sayılar, aynı testin farklı girdilerle kaç kez "
        "çalıştırıldığını gösterir.")
    belge.add_heading("6. Model Başarımı", 1)
    belge.add_paragraph(
        "Sahtecilik modelleri Tiny-GenImage veri setinin 8.000 görsellik alt kümesiyle "
        "geliştirilmiş (7.200 eğitim, 800 doğrulama), eğitimde hiç kullanılmayan 1.750 görselle "
        "ölçülmüştür.")
    tablo(belge, ["Model", "Doğruluk", "F1", "AUC", "Gerçeğe 'sahte' deme", "Sahteyi kaçırma"], [
        (ad, yuzde(m["dogruluk"]), ondalik(m["f1"]), ondalik(m["auc"]),
         yuzde(m["karisiklik_matrisi"][0][1] / sum(m["karisiklik_matrisi"][0])),
         yuzde(m["karisiklik_matrisi"][1][0] / sum(m["karisiklik_matrisi"][1])))
        for ad, m in modeller])
    belge.add_paragraph(
        "Xception, CNN+LSTM modelinden daha başarılıdır. Olası nedeni, Xception'ın ImageNet "
        "üzerinde önceden eğitilmiş, CNN+LSTM'in ise sıfırdan eğitilmiş olmasıdır.")
    belge.add_heading("7. Bilinen Sınırlamalar", 1)
    maddeler(belge, [
        "Sahtecilik modelleri hata yapar; sonuçları kesin kanıt sayılamaz. Eğitimde olmayan yeni "
        "üreticilerde başarım daha düşük olabilir.",
        "Veri setinde gerçek ve üretilmiş görsellerin dosya biçimleri farklıdır. Etkisini azaltmak "
        "için hepsi aynı boyuta ve JPEG biçimine getirilmiştir; etki tamamen kalkmamış olabilir.",
        "Yapay zekâ etiketi silinebilir; etiket bulunmaması görselin gerçek olduğunu göstermez.",
        "Tekrar eden desenler ve aynı yazı tipindeki harfler kopyala-taşı analizinde yanlış "
        "uyarı verebilir.",
        "Kısmen görünen kişiler sayılmayabilir.",
        "Yaş tahmini aralık olarak verilir; doğruluğu bu projede ayrıca ölçülmemiştir."])
    belge.add_heading("8. Kod Kalitesi", 1)
    belge.add_paragraph(
        "SonarQube analizinde kalite kapısı geçilmiştir. Kapsam oranı yalnızca 'sahtecilik' "
        "paketini gösterir; arayüz Selenium ile sınandığından ve eğitim kodu uygulamanın parçası "
        "olmadığından orana dahil edilmemiştir.")
    ekran(belge, "sonarqube.png", "SonarQube analiz sonucu")
    belge.add_heading("9. Uygulama Ekranları", 1)
    for dosya, aciklama in (("kopyala_tasi.png", "Kopyala-taşı analizi"),
                            ("yapay_zeka.png", "İki modelle yapay zekâ tespiti"),
                            ("ai_etiketi.png", "Yapay zekâ etiketi incelemesi"),
                            ("kisi_yas.png", "Kişi sayısı ve yaş tahmini")):
        ekran(belge, dosya, aciklama)
    belge.add_paragraph(YZ_NOTU)
    belge.save(CIKTI / "STD_Test_Dokumani.docx")


def sartname_uret():
    belge = yeni_belge("Yazılım Geliştirme Sözleşmesi ve Şartnamesi")
    bolumler = [
        ("1. Taraflar", [
            "Yüklenici: Naciye Kaya (232803007)",
            "Müşteri: ........................................ (doldurulacak)"]),
        ("2. Tanımlar", [
            "Yazılım: Görsellerde sahtecilik izi arayan, kişi sayan ve yaş aralığı tahmin eden uygulama.",
            "Kopyala-taşı: Görselin bir bölgesinin aynı görselde başka yere kopyalanması.",
            "AI etiketi: Dosyada görselin yapay zekâ ile üretildiğini belirten üst veri."]),
        ("3. Konu ve Kapsam", [
            "Yüklenici, EK-A'daki işlevleri içeren yazılımı geliştirir, test eder ve kaynak koduyla teslim eder.",
            "Mobil uygulama, çok kullanıcılı kullanım ve video analizi kapsam dışıdır."]),
        ("4. Kurulum", [
            "Yazılım EK-B'deki sistem gereksinimlerini karşılayan bilgisayara kurulur.",
            "İlk kullanımda yaş modeli internetten indirilir."]),
        ("5. Teslimat ve Kabul", [
            "Teslimat; kaynak kodu, STD test dokümanını ve bu şartnameyi kapsar.",
            "Kabul, STD dokümanındaki test durumlarının tamamının geçmesiyle yapılır."]),
        ("6. Destek", [
            "Destek süresi: .................... (taraflarca belirlenecek)",
            "Destek, yazılım hatalarının giderilmesini kapsar; yeni işlevler ayrıca kararlaştırılır."]),
        ("7. Sorumluluğun Sınırları", [
            "Analiz sonuçları tahmindir; hukuki veya adli kanıt olarak kullanılamaz.",
            "Yaş tahmini kimlik ya da yaş doğrulama amacıyla kullanılamaz."]),
        ("8. Gizlilik ve Kişisel Veriler", [
            "Yüklenen görseller uygulama tarafından diske kaydedilmez ve dış bir servise gönderilmez.",
            "Yüz içeren görselleri kullanmak için gerekli izinleri almak kullanıcının sorumluluğundadır."]),
        ("9. Lisans", [
            "Kaynak kodun hakları yükleniciye aittir; müşteri yazılımı kullanma hakkına sahiptir.",
            "Üçüncü taraf bileşenler kendi lisanslarına tabidir. YOLOv8 AGPL-3.0, Tiny-GenImage ise "
            "ticari olmayan kullanım (CC BY-NC-SA 4.0) lisanslıdır; ticari kullanım için ayrıca "
            "değerlendirme gerekir."]),
        ("10. Bedel ve Ödeme", ["Çalışma ders projesi kapsamında hazırlanmıştır; bedel öngörülmemiştir."]),
        ("11. Fesih ve Uyuşmazlık", [
            "Taraflar yazılı bildirimle sözleşmeyi sona erdirebilir.",
            "Uyuşmazlıklar öncelikle görüşme yoluyla çözülür."]),
    ]
    for baslik, ogeler in bolumler:
        belge.add_heading(baslik, 1)
        maddeler(belge, ogeler)
    belge.add_heading("12. İmzalar", 1)
    tablo(belge, ["Yüklenici", "Müşteri"], [("Naciye Kaya\n\nTarih / İmza:", "\n\nTarih / İmza:")])

    belge.add_page_break()
    belge.add_heading("EK-A: İşlevsel Gereksinimler", 1)
    tablo(belge, ["No", "Gereksinim", "Çözüm"], [
        ("US-1", "Farklı formatlarda görsel yükleme", "JPEG, PNG, GIF, BMP, WEBP, TIFF; en fazla 20 MB"),
        ("US-2", "Anahtar nokta ile sahtecilik tespiti", "OpenCV ile SIFT, AKAZE ve ORB"),
        ("US-3", "Yapay zekâ ile sahtecilik tespiti", "Xception ve CNN+LSTM"),
        ("US-4", "Dosyada AI etiketi arama", "EXIF, PNG alanları, IPTC ve C2PA varlığı"),
        ("US-5", "Kişi sayısının tespiti", "YOLOv8"),
        ("US-6", "Yaş tahmini", "YuNet ile yüz bulma, ViT ile yaş aralığı")])
    belge.add_heading("EK-B: Sistem Gereksinimleri", 1)
    maddeler(belge, ["Python 3.11 ve requirements.txt içindeki paketler",
                     "Güncel bir web tarayıcısı",
                     "NVIDIA ekran kartı önerilir, zorunlu değildir"])
    belge.add_heading("EK-C: Yazılım Mimarisi", 1)
    tablo(belge, ["Katman", "Konum", "Görev"], [
        ("Sunum", "uygulama.py", "Streamlit arayüzü"),
        ("Servis", "sahtecilik/servis", "Analiz algoritmaları ve modeller"),
        ("Veri", "sahtecilik/veri", "Dosya doğrulama ve okuma")])
    belge.add_paragraph(
        "Modellerin bellekte tek kopya tutulması için ModelDeposu sınıfında Singleton kalıbı "
        "kullanılmıştır. Uygulama veritabanı kullanmadığından veritabanı normalizasyonu uygulanmaz.")
    belge.add_heading("EK-D: Teslim Edilecekler", 1)
    maddeler(belge, ["Kaynak kod: https://github.com/naceyee/gorsel-dogrulama",
                     "Task board: https://github.com/users/naceyee/projects/2",
                     "STD test dokümanı", "SonarQube analiz çıktısı"])
    belge.add_paragraph(YZ_NOTU)
    belge.save(CIKTI / "Yazilim_Sartnamesi.docx")


if __name__ == "__main__":
    okunan = [(ad, json.loads((KOK / "egitim" / "sonuclar" / f"{dosya}.json").read_text("utf-8")))
              for ad, dosya in (("Xception", "xception"), ("CNN + LSTM", "cnn_lstm"))]
    std_uret(test_sonuclari(sys.argv[1:]), okunan)
    sartname_uret()
    print("Dokümanlar üretildi:", CIKTI)
