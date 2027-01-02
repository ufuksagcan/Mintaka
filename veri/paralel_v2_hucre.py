# ============ 4. PARALEL VERİ v2 (dengeli, alan öncelikli) ============
# veri/paralel_v2_hazirla.py bu dosyayı veri notebook'unun 4. adımının yerine koyar. Notebook'un önceki
# hücrelerindeki adları kullanır: KOD, DILLER, CIKTI_KOK, log, atomik_yaz_json, _oturum, opus_korpuslar,
# satir_ciftleri, cift_uygun, lid_uygun, lid_model, opus_kodlari, hf_hub_download, HF_TOKEN, PARALEL_ES_ZAMANLI.
#
# v1'den farkları:
#  * Dil başına TEK ve EŞİT üst sınır (DIL_UST). Büyük diller sınırda durur, küçük diller ellerindeki her şeyi
#    alır. Sınırsız toplasaydık İspanyolca ile Türkmence arasında ~800 kat fark olurdu; eşit sınırla eğitimdeki
#    örnekleme payı diller arasında neredeyse eşit kalır (bkz. veri/ornekleme_simulasyon.py).
#  * Korpus başına 250 bin sınırı yok. v1'de küçük dillerin çoğu tek bir korpusa (NLLB) dayandığı için
#    Tswana, Wolof, Lingala gibi dillerde milyonlarca çift dururken 220 bin çiftte kalınmıştı.
#  * Kaynaklar gruplara ayrılır ve FLORES'e (Wikipedia/haber) benzeyenler önce gelir. Her grubun bir payı var;
#    payını dolduramayan grubun artığı sıradaki gruba geçer. Madenlenmiş web verisi (NLLB, CCMatrix...) en sona
#    kalır ve yalnızca boşluğu doldurur.
#  * OPUS'ta NLLB'si olmayan diller (Sorani Kürtçe, Kurmanci) için NLLB'nin AllenAI sürümü doğrudan okunur.
#  * Google SMOL (insan çevirisi, CC BY 4.0) küçük dillere eklenir.
#  * Aynı cümle (her iki taraf ayrı ayrı) dil başına en fazla CUMLE_TEKRAR_UST çiftte yer alabilir. İrlandaca'daki
#    178 bin çiftin tek bir spam cümleye bağlandığı türden çöp burada kesilir.
import re, gzip, hashlib
from collections import Counter

V2_SURUM = 2
DIL_UST = 1_150_000          # dil başına en fazla ham çift (temizlikten ~%10 düşer, eğitime ~1 M kalır)
CUMLE_TEKRAR_UST = 2         # aynı (normalize) cümle en fazla bu kadar çiftte
COP_ORAN = 0.05              # ilk 50 bin satırda kabul oranı bunun altındaysa korpus bırakılır
AZ_DIL = 200_000             # bundan az çifti olan dilde çöp oranı yüksek korpus bile sonuna kadar okunur
AZ_OPUS = 2_000_000          # OPUS'ta bundan az çift listelenen dile NLLB AllenAI de eklenir (OPUS'ta NLLB olsa bile)
V2_KOK = f"{CIKTI_KOK}/paralel"   # temizlik bu klasörü okur; v1 dosyalarıyla aynı ad ve biçim

# (grup adı, pay). Pay = bu gruptan alınacak en fazla çift; None = dil sınırına kadar.
# Sıra önemlidir: önce FLORES'e benzeyen insan çevirisi, en son madenlenmiş web.
GRUPLAR = [
    ("alan",       None),      # Wikipedia, haber, sağlık: FLORES ile aynı alan, insan çevirisi
    ("konusma",    None),      # TED, QED: insan çevirisi, temiz
    ("wiki_maden", 300_000),   # WikiMatrix: Wikipedia'dan madenlenmiş (alan doğru, kalite karışık)
    ("kisa",       100_000),   # Tatoeba: çok kısa cümleler; fazlası modeli kısa çıktıya iter
    ("resmi",      200_000),   # Europarl, BM, AB belgeleri
    ("diger",      100_000),   # sınıflandırılmamış küçük korpuslar
    ("altyazi",    100_000),   # OpenSubtitles
    ("dini",        20_000),   # İncil, Kuran: çapraz çarpım tekrarları çok
    ("maden",      None),      # NLLB, CCMatrix, ParaCrawl...: kalan boşluğu doldurur
]
_ALAN = {"wikimedia", "GlobalVoices", "News-Commentary", "WMT-News", "ALT", "tico-19", "Wikipedia", "SETIMES",
         "Bianet", "SMOL", "SMOL-doc", "TED2013-news", "StanfordNLP-NMT"}
_KONUSMA = {"TED2020", "NeuLab-TedTalks", "TED2013", "QED"}
_MADEN = {"NLLB", "NLLB-AllenAI", "CCMatrix", "ParaCrawl", "MultiParaCrawl", "ParaCrawl-Bonus", "CCAligned",
          "MultiCCAligned", "Samanantar", "HPLT", "MultiHPLT", "MaCoCu", "MultiMaCoCu", "Anuvaad", "pmindia",
          "JParaCrawl", "SCB_MT_EN_TH", "GoURMET", "XhosaNavy", "memat", "Joshua-IPC", "SPC", "LinguaTools-WikiTitles"}
_RESMI = {"Europarl", "UNPC", "MultiUN", "EUbookshop", "TildeMODEL", "DGT", "JRC-Acquis", "EMEA", "ECB",
          "infopankki", "EUconst", "ELRA-W0267", "ELRA-W0176", "ELRA-W0213"}
V2_HARIC = {"translatewiki"}   # yazılım arayüzü metinleri (menü, düğme); v1'in OPUS_HARIC listesine ek


def grup(ad):
    if ad in _ALAN or "wikipedia" in ad.lower() or "news" in ad.lower():
        return "alan"
    if ad in _KONUSMA:
        return "konusma"
    if ad == "WikiMatrix":
        return "wiki_maden"
    if ad == "Tatoeba":
        return "kisa"
    if ad in ("OpenSubtitles", "JESC"):
        return "altyazi"
    if ad in ("bible-uedin", "Tanzil"):
        return "dini"
    if ad in _MADEN:
        return "maden"
    if ad in _RESMI or ad.startswith(("ELRC", "ELRA")):
        return "resmi"
    return "diger"


# ---------- OPUS dışı kaynaklar ----------
NLLB_ALLENAI = "https://storage.googleapis.com/allennlp-data-bucket/nllb/"
NLLB_KOD = {"cmn_Hani": "zho_Hans", "yue_Hani": "yue_Hant", "ekk_Latn": "est_Latn"}


def nllb_allenai_ciftleri(korpus):
    """NLLB'nin AllenAI sürümü: satır = metin1<TAB>metin2<TAB>LASER puanı<TAB>...; puana göre azalan sıralı.
    Dosya adındaki dil sırası alfabetiktir, İngilizce sütunu ona göre seçilir."""
    with _oturum.get(korpus["url"], stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = False
        with gzip.GzipFile(fileobj=r.raw) as gz:
            for ham in io.TextIOWrapper(gz, encoding="utf-8", errors="replace"):
                p = ham.rstrip("\n").split("\t")
                if len(p) >= 2:
                    yield (p[0].strip(), p[1].strip()) if korpus["en_ilk"] else (p[1].strip(), p[0].strip())


def nllb_allenai_korpusu(x_kod):
    kod = NLLB_KOD.get(x_kod, x_kod)
    a, b = sorted(["eng_Latn", kod])
    url = f"{NLLB_ALLENAI}{a}-{b}.gz"
    try:
        r = _oturum.head(url, timeout=30)
        boyut = int(r.headers.get("content-length", 0))
    except Exception:
        return None
    if r.status_code != 200 or boyut < 10_000:     # yoksa Google 210 baytlık hata sayfası döner
        return None
    return {"corpus": "NLLB-AllenAI", "url": url, "en_ilk": a == "eng_Latn", "boyut": boyut}


def smol_ciftleri(korpus):
    yol = hf_hub_download("google/smol", korpus["dosya"], repo_type="dataset", token=HF_TOKEN or None)
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            d = json.loads(satir)
            if "srcs" in d:                                  # SmolDoc: belge, cümle cümle hizalı
                for en, x in zip(d["srcs"], d["trgs"]):
                    yield en.strip(), x.strip()
            else:                                            # SmolSent
                yield d["src"].strip(), d["trg"].strip()


def smol_korpuslari(x_kod):
    """SMOL'da İngilizce -> X dosyaları (en_<kod>.jsonl). Kod adayları OPUS kodlarıyla aynı (sw, ckb, yue...)."""
    try:
        from huggingface_hub import HfApi
        dosyalar = set(HfApi(token=HF_TOKEN or None).list_repo_files("google/smol", repo_type="dataset"))
    except Exception as e:
        log(f"  SMOL listesi alınamadı: {type(e).__name__}")
        return []
    sonuc = []
    for aday in KOD[x_kod][4]:
        for alt, ad in [("smolsent", "SMOL"), ("smoldoc", "SMOL-doc")]:
            d = f"{alt}/en_{aday}.jsonl"
            if d in dosyalar:
                sonuc.append({"corpus": ad, "dosya": d})
        if sonuc:
            break
    return sonuc


def ciftler(korpus):
    if korpus["corpus"] == "NLLB-AllenAI":
        return nllb_allenai_ciftleri(korpus)
    if korpus["corpus"].startswith("SMOL"):
        return smol_ciftleri(korpus)
    return satir_ciftleri(korpus)


# ---------- Toplama ----------
_NORM = re.compile(r"[\W_]+")


def _oz(s):
    return hashlib.blake2b(_NORM.sub("", s.casefold()).encode(), digest_size=8).digest()


class Toplayici:
    def __init__(self, x_kod, yazici):
        self.x_kod, self.h = x_kod, yazici
        self.kabul_x, self.kabul_en = KOD[x_kod][5], KOD["eng_Latn"][5]
        self.gorulen = set()
        self.say_en, self.say_x = Counter(), Counter()
        self.ist = Counter()
        self.korpus = Counter()
        self.grup = Counter()
        self.toplam = 0

    def oku(self, k, ust, atla=0):
        """k korpusundan en fazla ust çift alır; ilk atla satırı (önceki turda okunanlar) geçer.
        Döner: (alınan, okunan satır, korpus bitti mi)."""
        alinan = okunan = 0
        bitti = True
        try:
            for en, x in ciftler(k):
                okunan += 1
                if okunan <= atla:
                    continue
                if self.toplam >= AZ_DIL and okunan - atla >= 50_000 and alinan < COP_ORAN * (okunan - atla):
                    self.ist["birakilan_korpus"] += 1
                    break                                    # çoğu çöp: korpusu bırak
                if not cift_uygun(en, x, self.x_kod):
                    self.ist["elenen_kural"] += 1; continue
                ae, ax = _oz(en), _oz(x)
                cift = ae + ax
                if cift in self.gorulen:
                    self.ist["elenen_tekrar"] += 1; continue
                if self.say_en[ae] >= CUMLE_TEKRAR_UST or self.say_x[ax] >= CUMLE_TEKRAR_UST:
                    self.ist["elenen_cumle_tekrar"] += 1; continue
                if not (lid_uygun(x, self.kabul_x) and lid_uygun(en, self.kabul_en)):
                    self.ist["elenen_lid"] += 1; continue
                self.gorulen.add(cift)
                self.say_en[ae] += 1; self.say_x[ax] += 1
                self.h.write(f"{en.replace(chr(9), ' ')}\t{x.replace(chr(9), ' ')}\t{k['corpus']}\n")
                alinan += 1
                if alinan >= ust:
                    bitti = False
                    break
        except Exception as e:
            log(f"  {self.x_kod} / {k['corpus']}: {type(e).__name__}: {str(e)[:150]}")
        self.korpus[k["corpus"]] += alinan
        self.toplam += alinan
        return alinan, okunan, bitti

    def grubu_oku(self, ad, korpuslar, pay):
        """Grubun payını korpuslar arasında eşit böler; payını dolduramayanın artığı, dolduranlara ikinci
        (gerekirse üçüncü) turda dağıtılır. Böylece tek bir korpus grubu tek başına doldurmaz."""
        butce = min(pay if pay is not None else DIL_UST, DIL_UST - self.toplam)
        acik = {i: 0 for i in range(len(korpuslar))}        # korpus -> şimdiye kadar okunan satır
        alinan_grup = 0
        for _ in range(3):
            kalan = butce - alinan_grup
            if kalan <= 0 or not acik:
                break
            sira = list(acik)
            for j, i in enumerate(sira):
                kalan = butce - alinan_grup
                if kalan <= 0:
                    break
                esit = -(-kalan // (len(sira) - j))           # kalan korpuslar arasında eşit (yukarı yuvarlı)
                alinan, okunan, bitti = self.oku(korpuslar[i], esit, atla=acik[i])
                alinan_grup += alinan
                if bitti:
                    del acik[i]
                else:
                    acik[i] = okunan
        self.grup[ad] += alinan_grup


def paralel_v2_indir(x_kod):
    hedef = f"{V2_KOK}/eng_Latn-{x_kod}.tsv.gz"
    rapor = hedef.replace(".tsv.gz", ".json")
    if os.path.exists(hedef) and os.path.exists(rapor) and json.load(open(rapor)).get("v2_surum") == V2_SURUM:
        return x_kod, json.load(open(rapor))
    opus = [k for k in opus_korpuslar(x_kod) if k["corpus"] not in V2_HARIC]
    ekler = smol_korpuslari(x_kod)
    opus_toplam = sum(int(k.get("alignment_pairs") or 0) for k in opus)
    if not any(k["corpus"] == "NLLB" for k in opus) or opus_toplam < AZ_OPUS:
        k = nllb_allenai_korpusu(x_kod)
        if k:
            ekler.append(k)
    gruplar = {ad: [] for ad, _ in GRUPLAR}
    for k in opus + ekler:
        gruplar[grup(k["corpus"])].append(k)
    for ad in gruplar:   # grup içinde büyükten küçüğe (madende en temiz/en büyük önce)
        gruplar[ad].sort(key=lambda k: -int(k.get("alignment_pairs") or k.get("boyut") or 0))

    gecici = f"{CIKTI_KOK}/_gecici/eng_Latn-{x_kod}.tsv.gz"
    with gzip.open(gecici, "wt", encoding="utf-8", compresslevel=6) as h:
        t = Toplayici(x_kod, h)
        for ad, pay in GRUPLAR:
            if t.toplam >= DIL_UST:
                break
            if gruplar[ad]:
                t.grubu_oku(ad, gruplar[ad], pay)
    istat = {"kod": x_kod, "v2_surum": V2_SURUM, "toplam": t.toplam, "grup": dict(t.grup),
             "korpus": dict(t.korpus), **{k: int(v) for k, v in t.ist.items()},
             "elenen_lid": int(t.ist["elenen_lid"])}
    if t.toplam == 0:
        os.remove(gecici)
        return x_kod, istat
    os.replace(gecici, hedef)
    atomik_yaz_json(rapor, istat)
    return x_kod, istat


if ADIM_PARALEL:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(V2_KOK, exist_ok=True)
    if LID_FILTRE:
        lid_model()
    opus_kodlari("eng_Latn")
    hedefler = [d[2] for d in DILLER if d[2] != "eng_Latn" and d[2] in SECILI]
    log(f"Paralel v2: {len(hedefler)} dil, {PARALEL_ES_ZAMANLI} süreç, dil başına en fazla {DIL_UST:,} çift")
    with ProcessPoolExecutor(PARALEL_ES_ZAMANLI, mp_context=mp.get_context("fork")) as ex:
        isler = {ex.submit(paralel_v2_indir, k): k for k in hedefler}
        for i in as_completed(isler):
            k = isler[i]
            try:
                _, ist = i.result()
                log(f"  {KOD[k][1]:24s} {ist['toplam']:>10,} çift | gruplar {ist['grup']}")
            except Exception as e:
                log(f"  {KOD[k][1]:24s} HATA: {e}")
                traceback.print_exc()
