# Mintaka · çok dilli tokenizer (SentencePiece unigram)
#
# Temiz veriden (mintaka-veri-temizlik-1..5 notebook'larının Output'u, mintaka_veri_temiz/) dillere dengeli bir
# örneklem çeker ve aynı örneklemle birkaç sözlük boyutunda SentencePiece modeli eğitir.
#
# Dengeli örneklem: dil l'nin payı  q_l ∝ n_l ** ALFA  (n_l = o dilde eldeki karakter). ALFA=1 veriyle orantılı,
# ALFA=0 her dile eşit pay demek. 0,3 büyük dilleri kısar, küçükleri yukarı çeker (NLLB/mT5'teki sıcaklıklı
# örneklemle aynı fikir).
#
# Kaggle'da script olarak çalışır (tokenizer/kaggle_gonder.py gönderir); girişler /kaggle/input altında aranır.
# Yerelde deneme:  python tokenizer/mintaka_tokenizer.py --giris /yol/veri --cikis /tmp/tok --sozluk 8000 --toplam 2e7
import argparse, csv, glob, gzip, io, json, math, os, random, re, time, unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool

try:
    import sentencepiece as spm
except ImportError:                       # Kaggle imajında yoksa
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "sentencepiece"], check=True)
    import sentencepiece as spm

# NLLB-200 / FLORES-200'ün 202 dil kodu. Etiketler şimdiden sözlüğe konur, böylece 110 dilden ~200 dile
# çıkarken tokenizer'ı yeniden eğitmek (ve gömme tablosunu bozmak) gerekmez.
FLORES200 = """ace_Arab ace_Latn acm_Arab acq_Arab aeb_Arab afr_Latn ajp_Arab aka_Latn amh_Ethi apc_Arab arb_Arab
ars_Arab ary_Arab arz_Arab asm_Beng ast_Latn awa_Deva ayr_Latn azb_Arab azj_Latn bak_Cyrl bam_Latn ban_Latn bel_Cyrl
bem_Latn ben_Beng bho_Deva bjn_Arab bjn_Latn bod_Tibt bos_Latn bug_Latn bul_Cyrl cat_Latn ceb_Latn ces_Latn cjk_Latn
ckb_Arab crh_Latn cym_Latn dan_Latn deu_Latn dik_Latn dyu_Latn dzo_Tibt ell_Grek eng_Latn epo_Latn est_Latn eus_Latn
ewe_Latn fao_Latn pes_Arab fij_Latn fin_Latn fon_Latn fra_Latn fur_Latn fuv_Latn gla_Latn gle_Latn glg_Latn grn_Latn
guj_Gujr hat_Latn hau_Latn heb_Hebr hin_Deva hne_Deva hrv_Latn hun_Latn hye_Armn ibo_Latn ilo_Latn ind_Latn isl_Latn
ita_Latn jav_Latn jpn_Jpan kab_Latn kac_Latn kam_Latn kan_Knda kas_Arab kas_Deva kat_Geor knc_Arab knc_Latn kaz_Cyrl
kbp_Latn kea_Latn khm_Khmr kik_Latn kin_Latn kir_Cyrl kmb_Latn kon_Latn kor_Hang kmr_Latn lao_Laoo lvs_Latn lij_Latn
lim_Latn lin_Latn lit_Latn lmo_Latn ltg_Latn ltz_Latn lua_Latn lug_Latn luo_Latn lus_Latn mag_Deva mai_Deva mal_Mlym
mar_Deva min_Latn mkd_Cyrl plt_Latn mlt_Latn mni_Beng khk_Cyrl mos_Latn mri_Latn zsm_Latn mya_Mymr nld_Latn nno_Latn
nob_Latn npi_Deva nso_Latn nus_Latn nya_Latn oci_Latn gaz_Latn ory_Orya pag_Latn pan_Guru pap_Latn pol_Latn por_Latn
prs_Arab pbt_Arab quy_Latn ron_Latn run_Latn rus_Cyrl sag_Latn san_Deva sat_Beng scn_Latn shn_Mymr sin_Sinh slk_Latn
slv_Latn smo_Latn sna_Latn snd_Arab som_Latn sot_Latn spa_Latn als_Latn srd_Latn srp_Cyrl ssw_Latn sun_Latn swe_Latn
swh_Latn szl_Latn tam_Taml tat_Cyrl tel_Telu tgk_Cyrl tgl_Latn tha_Thai tir_Ethi taq_Latn taq_Tfng tpi_Latn tsn_Latn
tso_Latn tuk_Latn tum_Latn tur_Latn twi_Latn tzm_Tfng uig_Arab ukr_Cyrl umb_Latn urd_Arab uzn_Latn vec_Latn vie_Latn
war_Latn wol_Latn xho_Latn ydd_Hebr yor_Latn yue_Hant zho_Hans zho_Hant zul_Latn""".split()

# Eğitimde işe yarayacak birkaç özel işaret ve ileride gerekebilecek boş yerler.
OZEL = ["<mask>", "<sep>", "<bt>", "<yapay>"] + [f"<bos_{i}>" for i in range(16)]

ENG = "eng_Latn"

# Normalleştirme ("koru"): metne neredeyse hiç dokunmaz. Yalnızca boşluk türleri tek boşluğa, kontrol karakterleri ve
# BOM silinir. nmt_nfkc'nin aksine Farsçadaki ZWNJ, Khmerce/Laoca ZWSP, tam genişlikli CJK noktalama, Hint dillerindeki
# nuktalı harfler, Tay/Lao sara am, Ermenice և ve Yorubaca birleşik vurgular olduğu gibi kalır; böylece
# decode(encode(x)) == x olur ve FLORES'te "mükemmel çeviri" tavanı her dilde ~100 chrF++ olur.
BOSLUK = [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F]
SIL = [*range(0x01, 0x09), *range(0x0E, 0x20), 0x7F, *range(0x80, 0x85), *range(0x86, 0xA0), 0xFEFF, 0xFFFD]
KORU_TABLO = {**{c: " " for c in BOSLUK}, **{c: None for c in SIL}, 0: None}


def koru_tsv(yol):
    """SentencePiece'in normalization_rule_tsv dosyası: kaynak kod noktası <TAB> hedef (boş = sil)."""
    with open(yol, "w") as h:
        for c in BOSLUK:
            h.write(f"{c:X}\t20\n")
        for c in SIL:
            h.write(f"{c:X}\t\n")


def koru(metin):
    """Tokenizer'ın koru normalleştirmesinin Python karşılığı (boşlukları da SentencePiece gibi tekler)."""
    return " ".join(metin.translate(KORU_TABLO).split())
MIN_SATIR, MAX_SATIR = 10, 2000          # karakter; SentencePiece 4192 bayttan uzun satırı zaten atlar


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dosyalari_bul(kokler):
    """mintaka_veri_temiz/ klasörlerindeki tek dilli ve paralel dosyaları dile göre toplar."""
    tek, par = {}, {}
    for kok in kokler:
        for yol in glob.glob(f"{kok}/**/tek_dilli/*.jsonl.gz", recursive=True):
            tek[os.path.basename(yol)[:-len(".jsonl.gz")]] = yol
        for yol in glob.glob(f"{kok}/**/paralel/eng_Latn-*.tsv.gz", recursive=True):
            par[os.path.basename(yol)[len("eng_Latn-"):-len(".tsv.gz")]] = yol
    return tek, par


def satirlar_tek(yol):
    """Tek dilli belgeleri satırlara böler."""
    with gzip.open(yol, "rt", encoding="utf-8") as h:
        for s in h:
            try:
                metin = json.loads(s)["text"]
            except Exception:
                continue
            for satir in metin.split("\n"):
                satir = satir.strip()
                if MIN_SATIR <= len(satir) <= MAX_SATIR:
                    yield satir


def satirlar_par(yol):
    """(ingilizce, x) çiftleri."""
    with gzip.open(yol, "rt", encoding="utf-8") as h:
        for s in h:
            p = s.rstrip("\n").split("\t")
            if len(p) >= 2:
                yield p[0].strip(), p[1].strip()


def olc(gorev):
    """Bir dosyadaki toplam karakteri (uygun satırlar) sayar. Tam okuma; Kaggle'da 4 çekirdekte birkaç dakika."""
    tur, kod, yol = gorev
    x = e = 0
    if tur == "tek":
        for s in satirlar_tek(yol):
            x += len(s)
    else:
        for en, xs in satirlar_par(yol):
            if MIN_SATIR <= len(xs) <= MAX_SATIR:
                x += len(xs)
            if MIN_SATIR <= len(en) <= MAX_SATIR:
                e += len(en)
    return tur, kod, x, e


def ornekle(gorev):
    """Dosyadan oranla rastgele satır seçer. Seçilenlerin ~%1'i (dil başına en fazla 2000) ölçüm için ayrılır."""
    tur, kod, yol, p_x, p_en, tohum, gecici = gorev
    rnd = random.Random(tohum)
    yazilan = Counter()
    hx = open(f"{gecici}/{kod}.{tur}.txt", "w", encoding="utf-8")
    he = open(f"{gecici}/{ENG}.{kod}.par.txt", "w", encoding="utf-8") if tur == "par" else None
    ayri = defaultdict(list)

    def yaz(dil, s, h):
        if rnd.random() < 0.01 and len(ayri[dil]) < 2000:
            ayri[dil].append(s)
        else:
            h.write(s + "\n")
            yazilan[dil] += len(s)

    if tur == "tek":
        for s in satirlar_tek(yol):
            if rnd.random() < p_x:
                yaz(kod, s, hx)
    else:
        for en, xs in satirlar_par(yol):
            if p_x > 0 and MIN_SATIR <= len(xs) <= MAX_SATIR and rnd.random() < p_x:
                yaz(kod, xs, hx)
            if p_en > 0 and MIN_SATIR <= len(en) <= MAX_SATIR and rnd.random() < p_en:
                yaz(ENG, en, he)
    hx.close()
    if he:
        he.close()
    return dict(yazilan), dict(ayri)


FLORES_AD = {"cmn_Hani": "zho_Hans", "yue_Hani": "yue_Hant", "ekk_Latn": "est_Latn"}


def flores_olc(klasor, modeller, diller, cikti):
    """FLORES-200 devtest'te her dil için:
    tavan_chrf++ : chrF++(decode(encode(referans)), referans). Kusursuz çeviri bile bundan yüksek puan alamaz.
    parite       : dilin token sayısı / aynı cümlelerin İngilizce token sayısı (FLORES cümleleri birbirinin çevirisi).
                   1'e yakın ve diller arasında dar bir aralık = adil tokenizer."""
    try:
        import sacrebleu
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "sacrebleu"], check=True)
        import sacrebleu

    def oku(k):
        yol = glob.glob(f"{klasor}/**/devtest/{FLORES_AD.get(k, k)}.devtest", recursive=True)
        return open(yol[0], encoding="utf-8").read().rstrip("\n").split("\n") if yol else None

    satirlar = []
    for m in modeller:
        sp = spm.SentencePieceProcessor(model_file=m)
        en = sum(map(len, sp.encode(oku(ENG))))
        for k in diller:
            ref = oku(k)
            if not ref:
                continue
            ids = sp.encode(ref)
            tavan = sacrebleu.corpus_chrf([sp.decode(i) for i in ids], [ref], word_order=2).score
            satirlar.append([os.path.basename(m)[:-6], k, round(tavan, 2), round(sum(map(len, ids)) / en, 3)])
        r = [s for s in satirlar if s[0] == os.path.basename(m)[:-6]]
        p = sorted(s[3] for s in r)
        log(f"{os.path.basename(m)} FLORES: en düşük tavan {min(s[2] for s in r)}, 99 altı {sum(s[2] < 99 for s in r)} dil; "
            f"parite medyan {p[len(p) // 2]}, en yüksek {p[-1]}")
    with open(cikti, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["model", "kod", "tavan_chrf++", "parite"])
        w.writerows(satirlar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--giris", nargs="*", default=["/kaggle/input"])
    ap.add_argument("--cikis", default="/kaggle/working/mintaka_tokenizer")
    ap.add_argument("--gecici", default="/tmp/mintaka_tok")
    ap.add_argument("--sozluk", default="32000,64000,128000", help="virgülle sözlük boyutları")
    ap.add_argument("--toplam", type=float, default=0.8e9, help="örneklemin toplam karakteri")
    ap.add_argument("--alfa", type=float, default=0.1)
    ap.add_argument("--en_fazla_satir", type=int, default=4_000_000, help="SentencePiece'e verilen en fazla satır")
    ap.add_argument("--kapsam", type=float, default=0.99995, help="character_coverage")
    ap.add_argument("--tohum", type=int, default=13)
    ap.add_argument("--normal", default="koru", choices=["koru", "nmt_nfkc"], help="normalleştirme")
    ap.add_argument("--flores", default=None, help="FLORES-200 klasörü (devtest/ içeren): tavan ve parite ölçümü")
    a = ap.parse_args()
    os.makedirs(a.cikis, exist_ok=True)
    os.makedirs(a.gecici, exist_ok=True)
    cekirdek = os.cpu_count() or 4
    t0 = time.time()

    tek, par = dosyalari_bul(a.giris)
    diller = sorted(set(tek) | set(par) | {ENG})
    log(f"{len(tek)} tek dilli, {len(par)} paralel dosya, {len(diller)} dil bulundu")
    assert tek or par, "Veri bulunamadı: kernel_sources ekli mi?"

    # 1) Her dilde eldeki karakter
    gorevler = [("tek", k, y) for k, y in tek.items()] + [("par", k, y) for k, y in par.items()]
    gorevler.sort(key=lambda g: -os.path.getsize(g[2]))
    eldeki = defaultdict(lambda: {"tek": 0, "par": 0})
    en_par = {}                                   # paralel dosyadaki İngilizce karakter
    with Pool(cekirdek) as pool:
        for tur, kod, x, e in pool.imap_unordered(olc, gorevler):
            eldeki[kod][tur] += x
            if tur == "par":
                en_par[kod] = e
                eldeki[ENG]["par"] += e
    n = {k: eldeki[k]["tek"] + eldeki[k]["par"] for k in diller}
    log(f"ölçüm bitti ({(time.time()-t0)/60:.1f} dk), toplam {sum(n.values())/1e9:.2f} milyar karakter")

    # 2) Dengeli bütçe: q ∝ n^alfa, elde olandan fazlası istenmez, artan pay diğerlerine dağıtılır
    butce, kalan, acik = {}, a.toplam, {k for k in diller if n[k] > 0}
    while acik:
        agirlik = {k: n[k] ** a.alfa for k in acik}
        top = sum(agirlik.values())
        dolan = {k for k in acik if kalan * agirlik[k] / top >= n[k]}
        if not dolan:
            for k in acik:
                butce[k] = kalan * agirlik[k] / top
            break
        for k in dolan:
            butce[k] = n[k]
            kalan -= n[k]
        acik -= dolan

    # İngilizce: tek dilli ve paralel tarafı eldekiyle orantılı payla
    oran = {k: min(1.0, 1.1 * butce.get(k, 0) / n[k]) if n[k] else 0 for k in diller}   # %10 pay, ayrılanlar için
    yeni = []
    for tur, kod, yol in gorevler:
        if tur == "tek":
            yeni.append((tur, kod, yol, oran[kod], 0.0))
        else:
            yeni.append((tur, kod, yol, oran[kod], oran[ENG]))
    gorevler = [g + (a.tohum * 1000 + i, a.gecici) for i, g in enumerate(yeni)]

    # 3) Örneklem
    yazilan, ayrilan = Counter(), defaultdict(list)
    with Pool(cekirdek) as pool:
        for yz, ay in pool.imap_unordered(ornekle, gorevler):
            yazilan.update(yz)
            for k, v in ay.items():
                ayrilan[k].extend(v)
    log(f"örneklem bitti ({(time.time()-t0)/60:.1f} dk), {sum(yazilan.values())/1e9:.3f} milyar karakter")

    egitim = f"{a.gecici}/egitim.txt"
    rnd = random.Random(a.tohum)
    satir_say = 0
    with open(egitim, "w", encoding="utf-8") as h:
        for yol in sorted(glob.glob(f"{a.gecici}/*.*.txt")):
            with open(yol, encoding="utf-8") as g:
                for s in g:
                    h.write(s)
                    satir_say += 1
            os.remove(yol)
    log(f"eğitim dosyası: {satir_say:,} satır")

    with open(f"{a.cikis}/orneklem_ozet.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["kod", "eldeki_milyon_karakter", "orneklem_milyon_karakter", "pay_%", "orneklenen_oran_%"])
        top = sum(yazilan.values())
        for k in sorted(diller, key=lambda k: -yazilan[k]):
            w.writerow([k, round(n[k] / 1e6, 1), round(yazilan[k] / 1e6, 2), round(100 * yazilan[k] / top, 2),
                        round(100 * yazilan[k] / n[k], 2) if n[k] else 0])

    # 4) Dil etiketleri: elimizdeki 110 dil + FLORES-200'ün tamamı, sabit sırada
    etiketler = [f"<{k}>" for k in sorted(set(diller) | set(FLORES200))]
    json.dump({"etiketler": etiketler, "egitim_dilleri": diller, "ozel": OZEL},
              open(f"{a.cikis}/dil_etiketleri.json", "w"), ensure_ascii=False, indent=1)

    # 5) SentencePiece
    boyutlar = [int(x) for x in a.sozluk.split(",")]
    if a.normal == "koru":
        koru_tsv(f"{a.cikis}/mintaka_koru.tsv")
        normal_ayar = dict(normalization_rule_tsv=f"{a.cikis}/mintaka_koru.tsv")
        beklenen = koru
    else:
        normal_ayar = dict(normalization_rule_name="nmt_nfkc")
        beklenen = lambda s: unicodedata.normalize("NFKC", s)
    for v in boyutlar:
        ad = f"mintaka_{v // 1000}k"
        log(f"{ad} eğitiliyor…")
        t1 = time.time()
        spm.SentencePieceTrainer.train(
            input=egitim, model_prefix=f"{a.cikis}/{ad}", model_type="unigram", vocab_size=v,
            character_coverage=a.kapsam, byte_fallback=True, split_digits=True,
            **normal_ayar, input_sentence_size=a.en_fazla_satir, shuffle_input_sentence=True,
            max_sentence_length=4192, num_threads=cekirdek, seed_sentencepiece_size=1_000_000,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3, pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>",
            eos_piece="</s>", control_symbols=etiketler + OZEL,
            minloglevel=1)
        log(f"{ad} bitti ({(time.time()-t1)/60:.1f} dk)")

    # 6) Ölçüm: her dilde ayrılmış satırlarda token/karakter, bayta düşme ve bilinmeyen oranı
    satirlar = []
    for v in boyutlar:
        ad = f"mintaka_{v // 1000}k"
        sp = spm.SentencePieceProcessor(model_file=f"{a.cikis}/{ad}.model")
        bayt = {i for i in range(sp.get_piece_size()) if sp.is_byte(i)}
        for k in diller:
            ornek = ayrilan.get(k, [])
            if not ornek:
                continue
            idler = sp.encode(ornek)
            tok = sum(map(len, idler))
            kar = sum(map(len, ornek))
            kelime = sum(len(s.split()) for s in ornek)
            b = sum(1 for ids in idler for i in ids if i in bayt)
            u = sum(1 for ids in idler for i in ids if i == sp.unk_id())
            ayni = sum(sp.decode(ids) == beklenen(s) for ids, s in zip(idler, ornek))
            satirlar.append([ad, k, len(ornek), round(100 * tok / kar, 2), round(tok / max(kelime, 1), 3),
                             round(100 * b / tok, 3), round(100 * u / tok, 4), round(100 * ayni / len(ornek), 1)])
    with open(f"{a.cikis}/tokenizer_rapor.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["model", "kod", "satir", "token_100_karakter", "token_kelime", "bayt_%", "bilinmeyen_%",
                    "geri_cevrilen_%"])
        w.writerows(satirlar)

    for v in boyutlar:
        ad = f"mintaka_{v // 1000}k"
        r = [s for s in satirlar if s[0] == ad]
        if not r:
            continue
        t = sorted(r, key=lambda s: s[3])
        ort = sum(s[3] for s in r) / len(r)
        log(f"{ad}: ortalama {ort:.1f} token/100 karakter; en verimli {t[0][1]} {t[0][3]}, "
            f"en pahalı {t[-1][1]} {t[-1][3]}; en yüksek bayt payı "
            f"{max(r, key=lambda s: s[5])[1]} %{max(s[5] for s in r)}")
    if a.flores:
        flores_olc(a.flores, [f"{a.cikis}/mintaka_{v // 1000}k.model" for v in boyutlar], diller,
                   f"{a.cikis}/flores_tavan.csv")
    os.remove(egitim)
    log(f"hepsi bitti ({(time.time()-t0)/60:.1f} dk). Çıktı: {a.cikis}")


if __name__ == "__main__":
    main()
