# Paralel veri v2 için Kaggle notebook'larını üretir (ve istenirse gönderir).
#
# Her notebook kendi dil grubunun İngilizce<->X verisini kaynaktan yeniden toplar (veri/paralel_v2_hucre.py:
# dil başına eşit üst sınır, FLORES'e benzeyen kaynaklar önce, NLLB AllenAI ve Google SMOL ekli), sonra aynı
# oturumda temizlik/mintaka_temizlik.ipynb kurallarıyla temizler. Yalnızca paralel veri; tek dilli veriye dokunmaz.
# Ham veri /tmp'de kalır, Output'a temiz veri yazılır: mintaka_veri_temiz/paralel/eng_Latn-<kod>.tsv.gz
# (v1 ile aynı biçim; eğitim scripti iki sürümü aynı anda görmesin, yalnız v2 çıktıları eklenmeli).
#
# Kaggle'da GPU/TPU istemez: CPU + internet. Her notebook 4 çekirdek, ~30 GB RAM.
#
# Kullanım (Kaggle API anahtarı ortamdayken):
#   python veri/paralel_v2_hazirla.py            # notebook'ları kaggle_kernels/ altına yazar, göndermez
#   python veri/paralel_v2_hazirla.py --gonder   # ayrıca Kaggle'a gönderip CPU'da başlatır
#   python veri/paralel_v2_hazirla.py --deneme   # tek notebook, 3 dil, dil başına 20 bin çift (hızlı kontrol)
#   python veri/paralel_v2_hazirla.py --diller tuk_Latn,yue_Hani --gonder   # yalnız bu diller, tek notebook (-ek)
import json, os, subprocess, sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{KOK}/temizlik")
from kaggle_hazirla import hucre, degistir, FLORES_HUCRE  # noqa: E402

PARCA_SAYISI = 5
KERNEL_ADI = "mintaka-paralel-v2"
KULLANICI = os.environ.get("KAGGLE_USERNAME", "ufuksacan")

# OPUS'ta İngilizce-X için listelenen çift sayısı (milyon; envanter.csv, 2026-12-29). Yük dağıtımı için.
OPUS_M = dict((k, float(v)) for k, v in (x.split() for x in """cmn_Hani 238.33|hin_Deva 81.77|spa_Latn 1344.36|arb_Arab 234.32|fra_Latn 1105.37|ben_Beng 86.68|por_Latn 660.6|ind_Latn 240.33|urd_Arab 35.11|rus_Cyrl 409.71|deu_Latn 921.56|jpn_Jpan 130.6|arz_Arab 0.15|mar_Deva 42.26|vie_Latn 159.09|tel_Telu 55.75|swh_Latn 31.96|hau_Latn 9.32|tur_Latn 268.59|tgl_Latn 75.23|tam_Taml 60.1|yue_Hani 0.2|pes_Arab 120.34|kor_Hang 92.44|amh_Ethi 16.71|tha_Thai 39.61|jav_Latn 19.34|ita_Latn 506.08|guj_Gujr 44.24|kan_Knda 40.2|yor_Latn 1.73|zsm_Latn 90.92|pbt_Arab 11.75|mya_Mymr 13.62|sun_Latn 12.56|pol_Latn 296.23|lin_Latn 2.94|ory_Orya 15.02|ukr_Cyrl 196.35|mal_Mlym 61.47|gaz_Latn 3.26|pan_Guru 16.23|uzn_Latn 32.52|nld_Latn 431.53|swe_Latn 312.77|dan_Latn 382.51|nob_Latn 239.19|fin_Latn 311.91|ces_Latn 400.09|slk_Latn 216.52|hun_Latn 293.55|ron_Latn 383.12|bul_Cyrl 253.04|ell_Grek 356.57|srp_Cyrl 131.75|hrv_Latn 184.53|bos_Latn 112.36|slv_Latn 153.45|lit_Latn 143.41|lvs_Latn 123|ekk_Latn 140.93|bel_Cyrl 47.99|cat_Latn 93.13|glg_Latn 34.9|eus_Latn 14.93|gle_Latn 35.51|cym_Latn 20.81|isl_Latn 41.33|als_Latn 112.13|mkd_Cyrl 44.96|mlt_Latn 31.66|ltz_Latn 24.83|heb_Hebr 117.25|azj_Latn 80.76|kaz_Cyrl 35.41|kir_Cyrl 21.63|tgk_Cyrl 14|tuk_Latn 0.35|kat_Geor 15.78|hye_Armn 18.44|khk_Cyrl 17.19|npi_Deva 23.45|sin_Sinh 35.01|khm_Khmr 8.42|lao_Laoo 6.35|uig_Arab 9.96|kmr_Latn 0.53|ckb_Arab 0.07|asm_Beng 5.27|tat_Cyrl 10.78|ceb_Latn 15.83|snd_Arab 10.82|mai_Deva 4.44|zul_Latn 4.76|xho_Latn 28.15|afr_Latn 49.88|som_Latn 11.07|ibo_Latn 6.93|kin_Latn 10.12|sna_Latn 9.47|plt_Latn 4.84|tir_Ethi 1.42|wol_Latn 1.57|twi_Latn 4.19|nya_Latn 1.66|sot_Latn 1.39|tsn_Latn 6.35|lug_Latn 3.64|hat_Latn 15.67""".split("|")))
EK_YUK = {"ckb_Arab": 3.0, "kmr_Latn": 0.5}   # NLLB AllenAI dosyası OPUS'ta görünmüyor ama büyük
assert len(OPUS_M) == 109


def parcalara_bol(diller, parca):
    # Az verili dillerde sınıra ulaşmak için daha çok satır okunur ve daha çok çöp elenir: yük ~ sqrt(eldeki)
    # yerine basitçe "okunacak satır" tahmini: sınıra ulaşan dillerde ~2x sınır, ulaşmayanlarda eldekinin tamamı.
    yuk = {k: min(2.3, OPUS_M[k] + EK_YUK.get(k, 0)) for k in diller}
    gruplar, toplam = [[] for _ in range(parca)], [0.0] * parca
    for k in sorted(yuk, key=yuk.get, reverse=True):
        i = toplam.index(min(toplam))
        gruplar[i].append(k)
        toplam[i] += yuk[k]
    return gruplar, toplam


def notebook_yap(no, toplam_parca, diller, deneme=False):
    veri = json.load(open(f"{KOK}/veri/mintaka_veri_110.ipynb", encoding="utf-8"))["cells"]
    temiz = json.load(open(f"{KOK}/temizlik/mintaka_temizlik.ipynb", encoding="utf-8"))["cells"]
    v2 = open(f"{KOK}/veri/paralel_v2_hucre.py", encoding="utf-8").read()
    src = lambda c: "".join(c["source"])
    hucreler = [hucre("markdown",
        f"# Mintaka · paralel veri v2, parça {no}/{toplam_parca}\n\n"
        f"Bu parçanın {len(diller)} dili: {', '.join(diller)}\n\n"
        "İngilizce↔X çiftleri kaynaktan toplanır (dil başına eşit üst sınır, önce Wikipedia/haber tarzı insan "
        "çevirisi, en son madenlenmiş web; OPUS + NLLB AllenAI + Google SMOL), sonra "
        "`temizlik/mintaka_temizlik.ipynb` kurallarıyla temizlenir. Output: `mintaka_veri_temiz/paralel/`. "
        "`veri/paralel_v2_hazirla.py` tarafından üretildi; elle düzenleme."),
        hucre("code", '!pip -q install "datasets>=3" "huggingface_hub>=0.25" fsspec aiohttp fasttext-predict')]

    for i, c in enumerate(veri):
        if c["cell_type"] != "code" or i == 1:
            continue
        s = src(c)
        if "# ============ AYARLAR ============" in s:
            s = degistir(s, 'CIKTI_KOK = "/kaggle/working/mintaka_veri"', 'CIKTI_KOK = "/tmp/mintaka_veri"')
            s = degistir(s, "ADIM_ENVANTER = True", "ADIM_ENVANTER = False")
            s = degistir(s, "ADIM_FLORES = True", "ADIM_FLORES = False     # aşağıdaki FLORES hücresi yapıyor")
            s = degistir(s, "ADIM_TEK_DILLI = True", "ADIM_TEK_DILLI = False  # v2 yalnızca paralel veri")
            s += f"\n\n# Bu parçanın dilleri\nSECILI = {sorted(diller)!r}\n"
        if "# ============ 2. FLORES+" in s:
            hucreler.append(hucre("code", s))
            s = FLORES_HUCRE
        if "# ============ 3. TEK DİLLİ" in s:
            continue
        if "# ============ 4. PARALEL" in s:
            # v1 hücresinin yardımcıları (uzak_zip_ac, satir_ciftleri, cift_uygun) kalır, toplama v2 ile değişir
            assert s.count("def paralel_indir") == 1
            s = s.split("def paralel_indir")[0].rstrip() + "\n\n\n" + v2
            if deneme:
                s = degistir(s, "DIL_UST = 1_150_000", "DIL_UST = 20_000   # DENEME")
        if "# ============ ÖZET" in s:
            s = degistir(s, "for sira, ad, kod, *_ in DILLER:", "for sira, ad, kod, *_ in [d for d in DILLER if d[2] in SECILI]:")
            s += '\nos.makedirs("/kaggle/working", exist_ok=True)\nozet.to_csv("/kaggle/working/ham_ozet.csv", index=False)'
            s += ('\nimport glob\npd.DataFrame([json.load(open(p)) for p in glob.glob(f"{V2_KOK}/*.json")])'
                  '.to_csv("/kaggle/working/ham_v2_rapor.csv", index=False)')
        hucreler.append(hucre("code", s))

    hucreler.append(hucre("markdown", "## Temizlik"))
    for i, c in enumerate(temiz):
        if c["cell_type"] != "code" or i == 1:
            continue
        s = src(c)
        if "# ============ AYARLAR ============" in s:
            s = degistir(s, 'GIRIS_KOK = "/kaggle/input/mintaka-veri"', 'GIRIS_KOK = "/tmp/mintaka_veri"')
            s = degistir(s, "ADIM_TEK_DILLI = True", "ADIM_TEK_DILLI = False")
        if "# ============ ÇALIŞTIR" in s:
            s = degistir(s, "gorevler = gorevler[PARCA[0]::PARCA[1]]",
                         "gorevler = [g for g in gorevler if g[1] in SECILI]")
        hucreler.append(hucre("code", s))

    return {"cells": hucreler, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    deneme = "--deneme" in sys.argv
    secili = next((a.split("=", 1)[1] if "=" in a else sys.argv[sys.argv.index(a) + 1]
                   for a in sys.argv if a.startswith("--diller")), None)
    if deneme:
        gruplar, toplam = [["ckb_Arab", "tsn_Latn", "tur_Latn"]], [0.0]
    elif secili:
        gruplar, toplam = [secili.split(",")], [0.0]
    else:
        gruplar, toplam = parcalara_bol(sorted(OPUS_M), PARCA_SAYISI)
    cikti = f"{KOK}/kaggle_kernels"
    for no, diller in enumerate(gruplar, 1):
        ad = f"{KERNEL_ADI}-deneme" if deneme else f"{KERNEL_ADI}-ek" if secili else f"{KERNEL_ADI}-{no}"
        d = f"{cikti}/{ad}"
        os.makedirs(d, exist_ok=True)
        json.dump(notebook_yap(no, len(gruplar), diller, deneme), open(f"{d}/{ad}.ipynb", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        json.dump({"id": f"{KULLANICI}/{ad}", "title": ad, "code_file": f"{ad}.ipynb", "language": "python",
                   "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                   "enable_internet": True, "dataset_sources": [], "kernel_sources": [], "competition_sources": []},
                  open(f"{d}/kernel-metadata.json", "w"), indent=1)
        print(f"{ad}: {len(diller)} dil, yük ~{toplam[no-1]:.1f}")
        if "--gonder" in sys.argv:
            r = subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True)
            print("  ", (r.stdout + r.stderr).strip()[-500:])
            print(f"   https://www.kaggle.com/code/{KULLANICI}/{ad}")


if __name__ == "__main__":
    main()
