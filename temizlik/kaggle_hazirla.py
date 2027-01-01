# Colab'sız, Drive'sız Kaggle kurulumu: her Kaggle notebook'u kendi dil grubunun ham verisini kaynaktan
# (FineWeb-2 / FineWeb, OPUS) yeniden indirir ve aynı oturumda temizler. Ham veri /tmp'de kalır;
# Output'a yalnızca temiz veri yazılır (Kaggle çıktı sınırı 20 GB).
#
# Kullanım (Kaggle API anahtarı ortamdayken, bilgisayardan ya da buradan):
#   python temizlik/kaggle_hazirla.py            # notebook'ları kaggle_kernels/ altına yazar
#   python temizlik/kaggle_hazirla.py --gonder   # ayrıca Kaggle'a gönderip CPU'da başlatır
#
# Dil başına tek dilli bütçe, ilk Colab çalıştırmasında inen miktarla aynıdır (ozet.csv), böylece veri
# boyutları değişmez. FLORES sızıntı listesi için: HF_TOKEN Kaggle secret'ı varsa FLORES+, yoksa herkese
# açık FLORES-200 arşivi (dl.fbaipublicfiles.com) kullanılır; sızıntı kontrolü için ikisi de yeterli.
import json, os, re, subprocess, sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARCA_SAYISI = 5
KERNEL_ADI = "mintaka-veri-temizlik"
KULLANICI = os.environ.get("KAGGLE_USERNAME", "ufuksacan")

# ilk Colab çalıştırmasının ozet.csv'si: kod -> (tek dilli milyon karakter, paralel çift)
OZET = """eng_Latn 222.8 0|cmn_Hani 492.9 500000|hin_Deva 227.9 500000|spa_Latn 408.9 500000|arb_Arab 285.6 500000|fra_Latn 395.5 500000|ben_Beng 212.0 500000|por_Latn 345.8 500000|ind_Latn 307.0 500000|urd_Arab 165.2 500000|rus_Cyrl 513.3 500000|deu_Latn 424.9 500000|jpn_Jpan 418.6 500000|arz_Arab 115.4 101566|mar_Deva 162.3 500000|vie_Latn 297.6 500000|tel_Telu 147.9 500000|swh_Latn 120.7 500000|hau_Latn 101.2 500000|tur_Latn 299.9 500000|tgl_Latn 145.1 500000|tam_Taml 176.1 500000|yue_Hani 95.9 156994|pes_Arab 283.6 500000|kor_Hang 285.5 500000|amh_Ethi 109.8 500000|tha_Thai 266.6 500000|jav_Latn 90.1 331347|ita_Latn 364.1 500000|guj_Gujr 143.0 500000|kan_Knda 144.6 500000|yor_Latn 73.8 336371|zsm_Latn 191.2 500000|pbt_Arab 108.9 369269|mya_Mymr 141.0 500000|sun_Latn 80.3 475319|pol_Latn 332.3 500000|lin_Latn 54.5 254055|ory_Orya 119.8 500000|ukr_Cyrl 277.2 500000|mal_Mlym 160.4 500000|gaz_Latn 63.6 255882|pan_Guru 123.1 500000|uzn_Latn 129.6 500000|nld_Latn 165.1 500000|swe_Latn 143.7 500000|dan_Latn 135.4 500000|nob_Latn 140.2 500000|fin_Latn 133.8 500000|ces_Latn 148.0 500000|slk_Latn 124.4 500000|hun_Latn 144.8 500000|ron_Latn 142.7 500000|bul_Cyrl 125.9 500000|ell_Grek 138.4 500000|srp_Cyrl 90.3 500000|hrv_Latn 102.5 500000|bos_Latn 111.2 500000|slv_Latn 105.9 500000|lit_Latn 112.3 500000|lvs_Latn 100.4 500000|ekk_Latn 104.9 500000|bel_Cyrl 76.9 500000|cat_Latn 105.1 500000|glg_Latn 72.6 500000|eus_Latn 66.6 500000|gle_Latn 57.6 500000|cym_Latn 59.8 500000|isl_Latn 79.5 500000|als_Latn 89.8 500000|mkd_Cyrl 80.3 500000|mlt_Latn 54.3 500000|ltz_Latn 50.1 285909|heb_Hebr 109.9 500000|azj_Latn 93.8 500000|kaz_Cyrl 84.8 500000|kir_Cyrl 62.4 373228|tgk_Cyrl 60.3 500000|tuk_Latn 45.7 19309|kat_Geor 84.8 500000|hye_Armn 69.0 500000|khk_Cyrl 70.9 436679|npi_Deva 84.5 500000|sin_Sinh 66.5 500000|khm_Khmr 68.2 500000|lao_Laoo 52.0 500000|uig_Arab 46.3 354020|kmr_Latn 51.5 78029|ckb_Arab 55.6 34020|asm_Beng 47.8 323070|tat_Cyrl 50.6 471883|ceb_Latn 44.8 403126|snd_Arab 48.5 500000|mai_Deva 31.4 252893|zul_Latn 42.7 302812|xho_Latn 45.1 422035|afr_Latn 74.9 500000|som_Latn 57.8 500000|ibo_Latn 39.6 500000|kin_Latn 47.3 281510|sna_Latn 39.6 350410|plt_Latn 47.7 500000|tir_Ethi 38.5 262506|wol_Latn 18.3 248279|twi_Latn 24.9 302493|nya_Latn 40.4 306529|sot_Latn 39.5 251663|tsn_Latn 23.5 255312|lug_Latn 30.2 277880|hat_Latn 45.3 373109"""
DIL = {k: (float(m), int(p)) for k, m, p in (x.split() for x in OZET.split("|"))}
assert len(DIL) == 110


def parcalara_bol():
    """Dilleri iş yüküne göre (tek dilli karakter + paralel çift) dengeli gruplara böler."""
    yuk = {k: m + p * 2e-4 for k, (m, p) in DIL.items()}   # 500 bin çift ~ 100 M karakter
    gruplar = [[] for _ in range(PARCA_SAYISI)]
    toplam = [0.0] * PARCA_SAYISI
    for k in sorted(yuk, key=yuk.get, reverse=True):
        i = toplam.index(min(toplam))
        gruplar[i].append(k)
        toplam[i] += yuk[k]
    return gruplar, toplam


def hucre(tur, metin):
    satirlar = metin.split("\n")
    c = {"cell_type": tur, "metadata": {}, "source": [s + "\n" for s in satirlar[:-1]] + [satirlar[-1]]}
    if tur == "code":
        c.update(outputs=[], execution_count=None)
    return c


def degistir(metin, eski, yeni):
    assert metin.count(eski) == 1, f"bulunamadı ya da birden fazla: {eski[:60]}"
    return metin.replace(eski, yeni)


FLORES_HUCRE = r'''# ============ FLORES (sızıntı listesi için) ============
# HF_TOKEN secret'ı varsa FLORES+ (veri notebook'unun kendi adımı), yoksa herkese açık FLORES-200 arşivi.
# Temizlik, flores/ altındaki TÜM dosyaların cümlelerini tek kümede toplar; dil adlarının eşleşmesi gerekmez.
import re, tarfile
if HF_TOKEN:
    flores_indir()
if len(os.listdir(f"{CIKTI_KOK}/flores/devtest")) < 100:
    url = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
    yol = f"{CIKTI_KOK}/_gecici/flores200.tar.gz"
    with _oturum.get(url, stream=True, timeout=300) as r, open(yol, "wb") as h:
        r.raise_for_status()
        for parca in r.iter_content(8 << 20):
            h.write(parca)
    sayi = 0
    with tarfile.open(yol) as t:
        for uye in t.getmembers():
            m = re.search(r"/(dev|devtest)/([A-Za-z]{3}_[A-Za-z]{4})\.(dev|devtest)$", uye.name)
            if not m or not uye.isfile():
                continue
            satirlar = t.extractfile(uye).read().decode("utf-8").splitlines()
            with open(f"{CIKTI_KOK}/flores/{m.group(1)}/{m.group(2)}.jsonl", "w", encoding="utf-8") as h:
                for s in satirlar:
                    h.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
            sayi += 1
    os.remove(yol)
    log(f"FLORES-200 arşivinden {sayi} dosya yazıldı.")
log("FLORES dosyası:", len(os.listdir(f"{CIKTI_KOK}/flores/dev")) + len(os.listdir(f"{CIKTI_KOK}/flores/devtest")))'''


def notebook_yap(no, diller):
    veri = json.load(open(f"{KOK}/veri/mintaka_veri_110.ipynb", encoding="utf-8"))["cells"]
    temiz = json.load(open(f"{KOK}/temizlik/mintaka_temizlik.ipynb", encoding="utf-8"))["cells"]
    src = lambda c: "".join(c["source"])
    hucreler = [hucre("markdown",
        f"# Mintaka · veri indirme + temizlik, parça {no}/{PARCA_SAYISI}\n\n"
        f"Bu parçanın {len(diller)} dili: {', '.join(diller)}\n\n"
        "Ham veri kaynaktan (FineWeb-2 / FineWeb, OPUS) `/tmp/mintaka_veri` içine iner, sonra "
        "`temizlik/mintaka_temizlik.ipynb` ile aynı kurallarla temizlenir. Output: `mintaka_veri_temiz/` "
        "(+ `ham_ozet.csv`). `temizlik/kaggle_hazirla.py` tarafından üretildi; elle düzenleme."),
        hucre("code", '!pip -q install "datasets>=3" "huggingface_hub>=0.25" fsspec aiohttp fasttext-predict')]

    butce = {k: int(DIL[k][0] * 1e6) for k in diller if DIL[k][0] > 0}
    for i, c in enumerate(veri):
        if c["cell_type"] != "code" or i == 1:
            continue
        s = src(c)
        if "# ============ AYARLAR ============" in s:
            s = degistir(s, 'CIKTI_KOK = "/kaggle/working/mintaka_veri"', 'CIKTI_KOK = "/tmp/mintaka_veri"')
            s = degistir(s, "ADIM_ENVANTER = True", "ADIM_ENVANTER = False   # bütçeler sabit (ilk çalıştırmayla aynı)")
            s = degistir(s, "ADIM_FLORES = True", "ADIM_FLORES = False     # aşağıdaki FLORES hücresi yapıyor")
            s += f"\n\n# Bu parçanın dilleri ve dil başına tek dilli bütçe (karakter)\nSECILI = {sorted(diller)!r}\nBUTCE = {butce!r}\n"
        if "# ============ 2. FLORES+" in s:
            hucreler.append(hucre("code", s))
            s = FLORES_HUCRE
        if "# ============ 3. TEK DİLLİ" in s:
            s = degistir(s, "butceler = tek_dilli_butceler()", "butceler = dict(BUTCE)")
        if "# ============ 4. PARALEL" in s:
            s = degistir(s, 'hedefler = [d[2] for d in DILLER if d[2] != "eng_Latn"]',
                         'hedefler = [d[2] for d in DILLER if d[2] != "eng_Latn" and d[2] in SECILI]')
        if "# ============ ÖZET" in s:
            s = degistir(s, "for sira, ad, kod, *_ in DILLER:", "for sira, ad, kod, *_ in [d for d in DILLER if d[2] in SECILI]:")
            s += '\nos.makedirs("/kaggle/working", exist_ok=True)\nozet.to_csv("/kaggle/working/ham_ozet.csv", index=False)'
        hucreler.append(hucre("code", s))

    hucreler.append(hucre("markdown", "## Temizlik"))
    for i, c in enumerate(temiz):
        if c["cell_type"] != "code" or i == 1:
            continue
        s = src(c)
        if "# ============ AYARLAR ============" in s:
            s = degistir(s, 'GIRIS_KOK = "/kaggle/input/mintaka-veri"', 'GIRIS_KOK = "/tmp/mintaka_veri"')
        if "# ============ ÇALIŞTIR" in s:
            s = degistir(s, "gorevler = gorevler[PARCA[0]::PARCA[1]]",
                         "gorevler = [g for g in gorevler[PARCA[0]::PARCA[1]] if g[1] in SECILI]")
        hucreler.append(hucre("code", s))

    return {"cells": hucreler, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    gruplar, toplam = parcalara_bol()
    cikti = f"{KOK}/kaggle_kernels"
    for no, diller in enumerate(gruplar, 1):
        ad = f"{KERNEL_ADI}-{no}"
        d = f"{cikti}/{ad}"
        os.makedirs(d, exist_ok=True)
        json.dump(notebook_yap(no, diller), open(f"{d}/{ad}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump({"id": f"{KULLANICI}/{ad}", "title": ad, "code_file": f"{ad}.ipynb", "language": "python",
                   "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                   "enable_internet": True, "dataset_sources": [], "kernel_sources": [], "competition_sources": []},
                  open(f"{d}/kernel-metadata.json", "w"), indent=1)
        print(f"{ad}: {len(diller)} dil, yük ~{toplam[no-1]:,.0f} M karakter")
        if "--gonder" in sys.argv:
            r = subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True)
            print("  ", (r.stdout + r.stderr).strip()[-500:])
            print(f"   https://www.kaggle.com/code/{KULLANICI}/{ad}")


if __name__ == "__main__":
    main()
