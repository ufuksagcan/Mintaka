# Mintaka çeviri modeli eğitimi (JAX/Flax, Kaggle TPU v5e-8 için; CPU/GPU'da da çalışır).
#
# Akış:
#   1. Temiz paralel veri (mintaka-veri-temizlik-1..5 Output'u, paralel/eng_Latn-*.tsv.gz) 64K tokenizer ile
#      tokenlanır (çok çekirdekli, birkaç dakika; /tmp'ye yazılır, Output'a girmez). Bu sırada her dil dosyasında
#      aynı cümlenin (iki taraf ayrı ayrı) en fazla TEKRAR_UST çiftte geçmesine izin verilir: temiz veride tek bir
#      cümleye yüzlerce hatta 178 bin farklı cümlenin bağlandığı çöp çiftler (NLLB/CCMatrix madenciliği) ve Kuran
#      çevirilerinin çapraz çarpımı (Tanzil) var; bu sınır onları atar (toplam çiftlerin ~%10'u).
#   2. Kodlayıcı-çözücü Transformer (derin kodlayıcı, sığ çözücü) sıfırdan eğitilir. Her çift iki yönde kullanılır:
#      X→İngilizce ve İngilizce→X. Kaynak dil verilmez (model kendisi anlar); çözücü hedef dil etiketiyle başlar
#      (<tur_Latn> gibi). Diller sıcaklıkla örneklenir (p ∝ n^(1/T)), küçük diller öne çekilir; bir dil bir sanal
#      dönemde en fazla --ust_tekrar kez tekrarlanır. Çiftler uzunluk kovalarına ayrılır (dolgu az olsun diye).
#   3. Öğrenme oranı: ısınma + 1/√adım, oturumun son --sogutma payında doğrusal olarak sıfıra iner (süre bitimine
#      göre). Soğuma başlarken ckpt_ana.msgpack kaydedilir; sonraki oturum (--devam) buradan sürer.
#   4. Belirli aralıklarla FLORES-200 dev kaybı ve birkaç yönde chrF++; oturum sonunda 109 dilin hepsinde
#      İngilizce↔X chrF++ (FLORES-200 devtest, 1012 cümlenin tamamı) ve birkaç sıfır-atış (İngilizcesiz) yön.
#   5. Süre dolmadan kontrol noktası (ckpt.msgpack), yalnız parametreler (model_bf16.msgpack) ve raporlar Output'a
#      yazılır. --devam ile sonraki oturum önceki Output'taki kontrol noktasından sürer.
#
# Çıktı (--cikis, varsayılan /kaggle/working/mintaka_egitim):
#   ckpt.msgpack, ckpt_ana.msgpack, model_bf16.msgpack, ayar.json, veri_ozet.csv, gunluk.csv (adım adım kayıp),
#   ara_degerlendirme.csv, flores_chrf.csv, ozet.json, ornek_ceviriler.txt
#
# Yerel küçük deneme:  python egitim/mintaka_egit.py --giris <veri> --tokenizer <mintaka_64k.model> --boyut test --saat 0.05
import argparse, csv, functools, glob, gzip, json, math, os, queue, re, shutil, subprocess, sys, tarfile, threading, time
import unicodedata
from multiprocessing import Pool

import numpy as np

PAD, UNK, BOS, EOS = 0, 1, 2, 3
MAX_TOKEN = 255                       # bir taraf en fazla 255 token; +</s> ya da +etiket ile 256'ya sığar
KOVALAR = (16, 24, 32, 48, 64, 96, 128, 192, 256)   # dizi uzunluğu kovaları (her biri bir kez derlenir)
CEVIRI_KOVALARI = (32, 64, 128, 256)  # çeviride kaynak uzunluğu kovaları; en uzun çıktı = 2 × kaynak kovası
TEKRAR_UST = 2                        # bir dil dosyasında aynı (normalize) cümle en fazla bu kadar çiftte yer alır
BOYUTLAR = {
    # d: gizli boyut, h: başlık, ff: ileri besleme, enc/dec: katman sayısı. Sözlük 64K, gömme paylaşımlı.
    "S": dict(d=512, h=8, ff=2048, enc=8, dec=2),
    "M": dict(d=512, h=8, ff=2048, enc=12, dec=4),
    "L": dict(d=1024, h=16, ff=4096, enc=12, dec=4),
    "test": dict(d=64, h=4, ff=128, enc=2, dec=1),
}
# bizim kod -> FLORES-200 dosya adı (FLORES-200'de Estonca est_Latn; FLORES+ ekk_Latn kullanır)
FLORES_AD = {"cmn_Hani": "zho_Hans", "yue_Hani": "yue_Hant", "ekk_Latn": "est_Latn"}
ARA_YONLER = [("eng_Latn", "tur_Latn"), ("tur_Latn", "eng_Latn"), ("eng_Latn", "cmn_Hani"),
              ("hin_Deva", "eng_Latn"), ("eng_Latn", "swh_Latn"), ("yor_Latn", "eng_Latn")]
SIFIR_ATIS = [("tur_Latn", "deu_Latn"), ("fra_Latn", "spa_Latn"), ("rus_Cyrl", "ukr_Cyrl"), ("hin_Deva", "ben_Beng")]
# Tokenizer (nmt_nfkc) tam genişlikli noktalamayı ASCII'ye çevirir (，→ ,). Çince/Japonca çıktıda geri çevrilir
# (kusursuz bir Çince çeviri bile bu yüzden FLORES'te chrF++ 78 alıyordu; düzeltmeyle 99).
CJK_DILLER = {"cmn_Hani", "yue_Hani", "jpn_Jpan"}
CJK_NOKTA = {",": "，", "!": "！", "?": "？", ":": "：", ";": "；", "(": "（", ")": "）"}
CJK_HARF = r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]"
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} dk]", *a, flush=True)


def bul(kokler, desen):
    for kok in kokler:
        yield from glob.glob(f"{kok}/**/{desen}", recursive=True)


def paket_kur():
    """Kaggle TPU imajında eksik olan paketleri, mevcut jax sürümünü bozmadan kurar."""
    eksik = []
    for mod, paket in [("flax", "flax"), ("optax", "optax"), ("sentencepiece", "sentencepiece"), ("sacrebleu", "sacrebleu")]:
        try:
            __import__(mod)
        except ImportError:
            eksik.append(paket)
    if eksik:
        import jax
        log("kuruluyor:", eksik)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *eksik, f"jax=={jax.__version__}"], check=True)


def kova_sec(n, kovalar):
    """n uzunluğunu alan en küçük kova."""
    return kovalar[min(int(np.searchsorted(np.array(kovalar), n)), len(kovalar) - 1)]


def cjk_noktalama(metin):
    """Çince/Japonca çıktıda, CJK karakterine bitişik ASCII noktalamayı tam genişliğe çevirir (1,000 gibi sayılar kalır)."""
    return re.sub(rf"(?<={CJK_HARF})[,!?:;()]|[,!?:;()](?={CJK_HARF})", lambda m: CJK_NOKTA[m.group(0)], metin)


def farsca_zwnj(metin):
    """Tokenizer Farsçadaki yarım boşluğu (ZWNJ) boşluğa çevirir; en sık yerlerde geri koyar (می‌ öneki, ‌ها eki, ‌تر/‌ترین)."""
    metin = re.sub(r"(?<![^\s])(ن?می) (?=\S)", "\\1\u200c", metin)
    return re.sub(r"(?<=\S) (ها|های|هایی|هایم|هایت|هایش|هایمان|هایتان|هایشان|تر|ترین)(?=[\s.,،؛!?؟]|$)", "\u200c\\1", metin)


def normal(metin):
    """Karşılaştırma için: NFKC + sıfır genişlikli boşluk/ayırıcılar boşluk + tek boşluk (tokenizer kayıplarını eşitler)."""
    metin = unicodedata.normalize("NFKC", metin).replace("\u200b", " ").replace("\u200c", " ").replace("\u200d", "")
    return " ".join(metin.split())


def son_isle(metin, dil):
    """Tokenizer normalleştirmesinin (nmt_nfkc) bozduğu yazım işaretlerini çıktıda onarır."""
    if dil in CJK_DILLER:
        return cjk_noktalama(metin)
    if dil == "pes_Arab":
        return farsca_zwnj(metin)
    return metin


# ----------------------------------------------------------------------------------------------- veri
def _anahtar(s):
    return hash(" ".join(s.lower().split()))


def tokenle(is_):
    yol, model, cikis = is_
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=model, num_threads=1)   # süreç başına tek iş parçacığı
    kod = os.path.basename(yol)[len("eng_Latn-"):-len(".tsv.gz")]
    en, xx, say_e, say_x = [], [], {}, {}
    n = 0
    with gzip.open(yol, "rt", encoding="utf-8") as h:
        for s in h:
            p = s.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            e, x = p[0].strip(), p[1].strip()
            if not e or not x:
                continue
            n += 1
            ke, kx = _anahtar(e), _anahtar(x)
            if say_e.get(ke, 0) >= TEKRAR_UST or say_x.get(kx, 0) >= TEKRAR_UST:
                continue
            say_e[ke] = say_e.get(ke, 0) + 1
            say_x[kx] = say_x.get(kx, 0) + 1
            en.append(e)
            xx.append(x)
    del say_e, say_x
    xs, xls, es, els = [np.zeros(0, np.uint16)], [np.zeros(0, np.uint8)], [np.zeros(0, np.uint16)], [np.zeros(0, np.uint8)]
    for i in range(0, len(en), 20000):
        e_ids, x_ids = sp.encode(en[i:i + 20000]), sp.encode(xx[i:i + 20000])
        tut = [j for j in range(len(e_ids)) if 1 <= len(e_ids[j]) <= MAX_TOKEN and 1 <= len(x_ids[j]) <= MAX_TOKEN]
        xs.append(np.fromiter((t for j in tut for t in x_ids[j]), dtype=np.uint16))
        xls.append(np.array([len(x_ids[j]) for j in tut], dtype=np.uint8))
        es.append(np.fromiter((t for j in tut for t in e_ids[j]), dtype=np.uint16))
        els.append(np.array([len(e_ids[j]) for j in tut], dtype=np.uint8))
    xl, el = np.concatenate(xls), np.concatenate(els)
    gecici = f"{cikis}/{kod}.tmp.npz"
    np.savez(gecici, x=np.concatenate(xs), xl=xl, e=np.concatenate(es), el=el, sayi=np.array([n, len(en), len(xl)]))
    os.replace(gecici, f"{cikis}/{kod}.npz")
    return kod, n, len(en), len(xl)


def veriyi_tokenle(giris, model, klasor):
    os.makedirs(klasor, exist_ok=True)
    dosyalar = sorted(set(bul(giris, "paralel/eng_Latn-*.tsv.gz")), key=os.path.getsize, reverse=True)
    assert dosyalar, "Paralel veri bulunamadı: kernel_sources ekli mi?"
    yapilacak = [d for d in dosyalar
                 if not os.path.exists(f"{klasor}/{os.path.basename(d)[len('eng_Latn-'):-len('.tsv.gz')]}.npz")]
    log(f"{len(dosyalar)} paralel dosya, {len(yapilacak)} tanesi tokenlanacak ({os.cpu_count()} çekirdek)")
    if yapilacak:
        with Pool(max(1, min(os.cpu_count() or 1, 64, len(yapilacak)))) as havuz:
            for kod, n, tekil, tut in havuz.imap_unordered(tokenle, [(d, model, klasor) for d in yapilacak]):
                log(f"  {kod}: {n:,} çift, tekrar sınırından sonra {tekil:,}, uzunluk sınırından sonra {tut:,}")


def olasilik(sayi, sicaklik, ust_tekrar):
    """p ∝ n^(1/T); bir dil bir sanal dönemde (N örnek) en fazla ust_tekrar × n örnek alır, artan pay dağıtılır."""
    sayi = sayi.astype(np.float64)
    N, w = sayi.sum(), sayi ** (1.0 / sicaklik)
    sabit = np.zeros(len(sayi), bool)
    while True:
        p = np.where(sabit, ust_tekrar * sayi / N, 0.0)
        p[~sabit] = (1 - p.sum()) * w[~sabit] / w[~sabit].sum()
        yeni = ~sabit & (p * N > ust_tekrar * sayi * (1 + 1e-9))
        if not yeni.any():
            return p
        sabit |= yeni


class Veri:
    """Tüm diller tek düz dizide; her örnek (dil, X aralığı, İngilizce aralığı). Sanal dönem = dil sıcaklığıyla örneklem."""

    def __init__(self, klasor, etiket_id, sicaklik, ust_tekrar, batch_token, ncihaz, tohum):
        self.diller = sorted(os.path.basename(y)[:-4] for y in glob.glob(f"{klasor}/*.npz") if ".tmp." not in y)
        xs, es, xls, els, dil, self.ham = [], [], [], [], [], {}
        for i, kod in enumerate(self.diller):
            z = np.load(f"{klasor}/{kod}.npz")
            xs.append(z["x"]); es.append(z["e"]); xls.append(z["xl"]); els.append(z["el"])
            dil.append(np.full(len(z["xl"]), i, np.int16))
            self.ham[kod] = z["sayi"].tolist()
        self.x, self.e = np.concatenate(xs), np.concatenate(es)
        self.xl, self.el = np.concatenate(xls), np.concatenate(els)
        self.xo = np.concatenate([[0], np.cumsum(self.xl, dtype=np.int64)[:-1]])
        self.eo = np.concatenate([[0], np.cumsum(self.el, dtype=np.int64)[:-1]])
        self.dil = np.concatenate(dil)
        self.sayi = np.array([len(a) for a in xls])
        self.bas = np.concatenate([[0], np.cumsum(self.sayi)[:-1]])
        uz = np.maximum(self.xl, self.el).astype(np.int32) + 1
        self.kova = np.searchsorted(np.array(KOVALAR), uz).astype(np.int8)
        self.dil_etiket = np.array([etiket_id[k] for k in self.diller], np.int32)
        self.eng_etiket = etiket_id["eng_Latn"]
        self.p = olasilik(self.sayi, sicaklik, ust_tekrar)
        # adım başına (dolgulu) token sabit; batch boyu cihaz sayısına bölünebilir olmalı
        self.B = {L: max(ncihaz, (batch_token // L) // ncihaz * ncihaz) for L in KOVALAR}
        self.rng = np.random.default_rng(tohum)
        pay = np.bincount(self.kova, minlength=len(KOVALAR)) / len(self.kova)
        log(f"veri: {len(self.diller)} dil, {len(self.dil):,} çift, {self.x.size + self.e.size:,} token; kova payı "
            + " ".join(f"{L}:{100 * q:.1f}%" for L, q in zip(KOVALAR, pay)))
        r = self.p * len(self.dil) / self.sayi
        o = np.argsort(self.sayi)
        log("en küçük diller (sanal dönem başına tekrar): "
            + ", ".join(f"{self.diller[i]} {self.sayi[i]:,} x{r[i]:.1f}" for i in o[:6]))

    def _diz(self, flat, off, ln, idx, L):
        n = ln[idx].astype(np.int64)
        ar = np.arange(L)
        m = ar[None] < n[:, None]
        poz = np.minimum(off[idx][:, None] + ar[None], len(flat) - 1)
        return np.where(m, flat[poz], 0).astype(np.int32), n

    def batch(self, idx, L):
        """idx örneklerinden (kaynak, çözücü girdisi, hedef) üretir; yön her örnek için rastgele."""
        X, xn = self._diz(self.x, self.xo, self.xl, idx, L)
        E, en = self._diz(self.e, self.eo, self.el, idx, L)
        x2e = self.rng.random(len(idx)) < 0.5
        r = np.arange(len(idx))
        kaynak = np.where(x2e[:, None], X, E)
        hedef_tok = np.where(x2e[:, None], E, X)
        kn = np.where(x2e, xn, en)
        hn = np.where(x2e, en, xn)
        kaynak[r, kn] = EOS
        etiket = np.where(x2e, self.eng_etiket, self.dil_etiket[self.dil[idx]])
        cozucu = np.concatenate([etiket[:, None], hedef_tok[:, :L - 1]], 1).astype(np.int32)
        hedef = hedef_tok.copy()
        hedef[r, hn] = EOS
        return kaynak, cozucu, hedef

    def donem(self):
        """Bir sanal dönemlik batch'ler (kova, örnek indeksleri), karışık sırayla."""
        N = len(self.dil)
        parca = []
        for i in range(len(self.diller)):
            k = int(round(N * self.p[i]))
            n = self.sayi[i]
            if k <= n:
                sec = self.rng.permutation(n)[:k]
            else:                      # küçük dil: her çift en az ⌊k/n⌋ kez, kalanı rastgele
                sec = np.concatenate([np.tile(np.arange(n), k // n), self.rng.permutation(n)[:k % n]])
            parca.append(self.bas[i] + sec)
        idx = np.concatenate(parca)
        kova = self.kova[idx]
        batchler = []
        for j, L in enumerate(KOVALAR):
            s = idx[kova == j]
            self.rng.shuffle(s)
            B = self.B[L]
            batchler += [(L, s[i:i + B]) for i in range(0, len(s) - B + 1, B)]
        for o in self.rng.permutation(len(batchler)):
            yield batchler[o]

    def akis(self, kuyruk_boyu=64):
        q = queue.Queue(kuyruk_boyu)

        def uret():
            while True:
                for L, idx in self.donem():
                    q.put(self.batch(idx, L))
        threading.Thread(target=uret, daemon=True).start()
        while True:
            yield q.get()


def flores_yukle(diller, gecici):
    """FLORES-200 dev/devtest (herkese açık arşiv). Dönüş: {dil: (dev cümleleri, devtest cümleleri)}."""
    url = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
    yol = f"{gecici}/flores200.tar.gz"
    try:
        if not os.path.exists(yol):
            import urllib.request
            urllib.request.urlretrieve(url, yol + ".tmp")
            os.replace(yol + ".tmp", yol)
        veri = {}
        with tarfile.open(yol) as t:
            for uye in t.getmembers():
                m = re.search(r"/(dev|devtest)/([A-Za-z]{3}_[A-Za-z]{4})\.(dev|devtest)$", uye.name)
                if m and uye.isfile():
                    veri[(m.group(1), m.group(2))] = t.extractfile(uye).read().decode("utf-8").splitlines()
        sonuc = {}
        for k in set(diller) | {"eng_Latn"}:
            f = FLORES_AD.get(k, k)
            if ("dev", f) in veri and ("devtest", f) in veri:
                sonuc[k] = (veri[("dev", f)], veri[("devtest", f)])
        eksik = sorted(set(diller) - set(sonuc))
        log(f"FLORES-200: {len(sonuc)} dil" + (f"; bulunamayan: {eksik}" if eksik else ""))
        return sonuc
    except Exception as hata:
        log("FLORES indirilemedi:", repr(hata)[:200])
        return {}


# ----------------------------------------------------------------------------------------------- model
def model_tanimla():
    import jax, jax.numpy as jnp
    import flax.linen as nn
    bf = jnp.bfloat16

    def sinus(L, d):
        poz = np.arange(L)[:, None]
        a = poz / (10000 ** (2 * np.arange(d // 2)[None] / d))
        return jnp.asarray(np.concatenate([np.sin(a), np.cos(a)], -1), jnp.float32)

    class Dikkat(nn.Module):
        d: int
        h: int
        p: float               # dikkat olasılıklarında dropout

        @nn.compact
        def __call__(self, x, kv, maske, egitim):
            dh = self.d // self.h
            q = nn.DenseGeneral((self.h, dh), use_bias=False, dtype=bf, name="q")(x)
            k = nn.DenseGeneral((self.h, dh), use_bias=False, dtype=bf, name="k")(kv)
            v = nn.DenseGeneral((self.h, dh), use_bias=False, dtype=bf, name="v")(kv)
            s = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) / np.sqrt(dh)
            s = jnp.where(maske, s, -1e9)
            w = nn.Dropout(self.p)(jax.nn.softmax(s, -1).astype(bf), deterministic=not egitim)
            o = jnp.einsum("bhqk,bkhd->bqhd", w, v)
            return nn.DenseGeneral(self.d, axis=(-2, -1), use_bias=False, dtype=bf, name="o")(o)

    class FFN(nn.Module):
        d: int
        ff: int
        p: float               # ara katman (GELU sonrası) dropout

        @nn.compact
        def __call__(self, x, egitim):
            x = jax.nn.gelu(nn.Dense(self.ff, dtype=bf)(x))
            x = nn.Dropout(self.p)(x, deterministic=not egitim)
            return nn.Dense(self.d, dtype=bf)(x)

    class Katman(nn.Module):
        d: int
        h: int
        ff: int
        p: float               # artık bağlantı dropout'u
        capraz: bool
        pd: float = 0.0
        pa: float = 0.0

        @nn.compact
        def __call__(self, x, maske, bellek, bellek_maske, egitim):
            dr = lambda y: nn.Dropout(self.p)(y, deterministic=not egitim)
            y = nn.RMSNorm(dtype=bf)(x)
            x = x + dr(Dikkat(self.d, self.h, self.pd, name="oz")(y, y, maske, egitim))
            if self.capraz:
                y = nn.RMSNorm(dtype=bf)(x)
                x = x + dr(Dikkat(self.d, self.h, self.pd, name="capraz")(y, bellek, bellek_maske, egitim))
            return x + dr(FFN(self.d, self.ff, self.pa)(nn.RMSNorm(dtype=bf)(x), egitim))

    class Mintaka(nn.Module):
        vocab: int
        d: int
        h: int
        ff: int
        enc: int
        dec: int
        p: float = 0.1
        pd: float = 0.0
        pa: float = 0.0

        def setup(self):
            self.gom = nn.Embed(self.vocab, self.d, dtype=bf, embedding_init=nn.initializers.normal(self.d ** -0.5))
            self.kod_k = [Katman(self.d, self.h, self.ff, self.p, False, self.pd, self.pa) for _ in range(self.enc)]
            self.coz_k = [Katman(self.d, self.h, self.ff, self.p, True, self.pd, self.pa) for _ in range(self.dec)]
            self.kod_norm = nn.RMSNorm(dtype=bf)
            self.coz_norm = nn.RMSNorm(dtype=bf)
            self.drop = nn.Dropout(self.p)

        def _gir(self, t, egitim):
            x = self.gom(t) * np.sqrt(self.d) + sinus(t.shape[1], self.d).astype(bf)
            return self.drop(x, deterministic=not egitim)

        def kodla(self, kaynak, egitim=False):
            m = (kaynak != PAD)[:, None, None, :]
            x = self._gir(kaynak, egitim)
            for k in self.kod_k:
                x = k(x, m, None, None, egitim)
            return self.kod_norm(x), m

        def gizli(self, cozucu, bellek, bellek_maske, egitim=False):
            L = cozucu.shape[1]
            m = jnp.tril(jnp.ones((L, L), bool))[None, None] & (cozucu != PAD)[:, None, None, :]
            x = self._gir(cozucu, egitim)
            for k in self.coz_k:
                x = k(x, m, bellek, bellek_maske, egitim)
            return self.coz_norm(x)

        def cikti(self, h):
            return self.gom.attend(h)

        def __call__(self, kaynak, cozucu, egitim=False):
            bellek, bm = self.kodla(kaynak, egitim)
            return self.cikti(self.gizli(cozucu, bellek, bm, egitim))

    return Mintaka


def kayip_hesapla(logits, hedef, ls):
    import jax, jax.numpy as jnp
    logits = logits.astype(jnp.float32)
    lse = jax.nn.logsumexp(logits, -1)
    nll = lse - jnp.take_along_axis(logits, hedef[..., None], -1)[..., 0]
    duz = lse - logits.mean(-1)
    m = (hedef != PAD).astype(jnp.float32)
    return (((1 - ls) * nll + ls * duz) * m).sum(), (nll * m).sum(), m.sum()


# ----------------------------------------------------------------------------------------------- ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--giris", nargs="*", default=["/kaggle/input"])
    ap.add_argument("--tokenizer", default=None, help="mintaka_64k.model (verilmezse girişte aranır)")
    ap.add_argument("--cikis", default="/kaggle/working/mintaka_egitim")
    ap.add_argument("--gecici", default="/tmp/mintaka")
    ap.add_argument("--boyut", default="M", choices=list(BOYUTLAR))
    ap.add_argument("--saat", type=float, default=8.3, help="oturumun toplam süresi (Kaggle TPU sınırı 9 saat)")
    ap.add_argument("--son_degerlendirme_dk", type=float, default=30, help="sona ayrılan süre (değerlendirme + kayıt)")
    ap.add_argument("--batch_token", type=int, default=65536, help="adım başına (dolgulu) hedef token")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--isinma", type=int, default=4000)
    ap.add_argument("--sogutma", type=float, default=0.15, help="eğitim süresinin son bu payında lr doğrusal olarak 0'a iner")
    ap.add_argument("--sicaklik", type=float, default=3.0)
    ap.add_argument("--ust_tekrar", type=float, default=5.0, help="bir dil bir sanal dönemde en fazla kaç kez tekrarlanır")
    ap.add_argument("--dropout", type=float, default=0.1, help="artık bağlantı ve gömme dropout'u")
    ap.add_argument("--dikkat_dropout", type=float, default=0.0)
    ap.add_argument("--ara_dropout", type=float, default=0.0, help="FFN ara katmanında dropout")
    ap.add_argument("--ara_dk", type=float, default=30, help="ara değerlendirme sıklığı (dakika)")
    ap.add_argument("--ckpt_dk", type=float, default=60, help="kontrol noktası sıklığı (dakika)")
    ap.add_argument("--son_cumle", type=int, default=1012, help="son değerlendirmede yön başına FLORES devtest cümlesi")
    ap.add_argument("--devam", action="store_true", help="girişteki ckpt_ana.msgpack / ckpt.msgpack'ten devam et")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--log_adim", type=int, default=200)
    a = ap.parse_args()

    paket_kur()
    import jax, jax.numpy as jnp, optax, sacrebleu
    import sentencepiece as spm
    from flax import serialization
    from flax.training import train_state
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    os.makedirs(a.cikis, exist_ok=True)
    os.makedirs(a.gecici, exist_ok=True)
    # Hızlandırıcı var mı? (ayrı süreçte bakılır; ana süreçte jax başlatılırsa tokenlamadaki fork güvensiz olur)
    r = subprocess.run([sys.executable, "-c", "import jax; d = jax.devices(); print(d[0].platform, len(d))"],
                       capture_output=True, text=True)
    log("hızlandırıcı:", (r.stdout.strip() or r.stderr.strip()[-300:]), "|", os.cpu_count(), "CPU çekirdeği")
    if a.boyut != "test" and not r.stdout.startswith(("tpu", "gpu")):
        sys.exit("HATA: TPU/GPU bulunamadı, oturum CPU'da açılmış. Kota harcamamak için duruyorum.")
    model_yolu = a.tokenizer or next(bul(a.giris, "mintaka_64k.model"))
    veriyi_tokenle(a.giris, model_yolu, f"{a.gecici}/token_v2")     # TPU başlatılmadan önce (fork güvenli olsun)
    log("cihazlar:", jax.devices())
    ncihaz = len(jax.devices())
    sp = spm.SentencePieceProcessor(model_file=model_yolu)
    V = sp.get_piece_size()
    etiket = {p[1:-1]: sp.piece_to_id(p) for p in (sp.id_to_piece(i) for i in range(4, 400))
              if re.fullmatch(r"<[a-z]{3}_[A-Za-z]{4}>", p)}

    veri = Veri(f"{a.gecici}/token_v2", etiket, a.sicaklik, a.ust_tekrar, a.batch_token, ncihaz,
                a.tohum + int(time.time()) % 1000)
    with open(f"{a.cikis}/veri_ozet.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["kod", "dosyadaki_cift", "tekrar_sinirindan_sonra", "uzunluk_sinirindan_sonra", "ornekleme_payi_%",
                    "sanal_donem_basina_tekrar"])
        for i, k in enumerate(veri.diller):
            w.writerow([k, *veri.ham[k], round(100 * veri.p[i], 3), round(veri.p[i] * len(veri.dil) / veri.sayi[i], 2)])
    flores = flores_yukle(veri.diller, a.gecici)
    if not flores:                       # FLORES yoksa (yerel deneme): ilk dilin son 200 çifti sahte küme olur
        d = veri.diller[0]
        son = range(veri.bas[0] + veri.sayi[0] - 200, veri.bas[0] + veri.sayi[0])
        xs = [sp.decode(veri.x[veri.xo[j]:veri.xo[j] + veri.xl[j]].tolist()) for j in son]
        es = [sp.decode(veri.e[veri.eo[j]:veri.eo[j] + veri.el[j]].tolist()) for j in son]
        flores = {d: (xs, xs), "eng_Latn": (es, es)}
        log("UYARI: FLORES yok, eğitim verisinden sahte değerlendirme kümesi kullanılıyor (yalnızca deneme için)")

    # --- model ve optimizasyon
    cfg = BOYUTLAR[a.boyut]
    Mintaka = model_tanimla()
    model = Mintaka(vocab=V, p=a.dropout, pd=a.dikkat_dropout, pa=a.ara_dropout, **cfg)
    ornek = jnp.ones((2, 32), jnp.int32)
    params = jax.jit(model.init)(jax.random.PRNGKey(a.tohum), ornek, ornek)["params"]
    n_param = sum(x.size for x in jax.tree_util.tree_leaves(params))
    n_gom = V * cfg["d"]
    log(f"Mintaka-{a.boyut}: {n_param / 1e6:.1f}M parametre (gömme {n_gom / 1e6:.1f}M, geri kalan {(n_param - n_gom) / 1e6:.1f}M)")

    # AdamW; öğrenme oranı her adımda dışarıdan verilir (süreye bağlı soğuma için)
    bozunma = lambda p: jax.tree_util.tree_map(lambda x: x.ndim > 1, p)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.scale_by_adam(b1=0.9, b2=0.98, eps=1e-8),
                      optax.add_decayed_weights(0.01, mask=bozunma))
    durum = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=opt)
    yeniden_isinma = None                 # yalnız parametreler yüklendiyse (eski biçim) kısa ısınma
    if a.devam:
        ckler = sorted(bul(a.giris, "ckpt_ana.msgpack"), key=os.path.getmtime) or \
            sorted(bul(a.giris, "ckpt.msgpack"), key=os.path.getmtime)
        if ckler:
            ham = open(ckler[-1], "rb").read()
            try:
                durum = serialization.from_bytes(durum, ham)
                log(f"devam: {ckler[-1]}, adım {int(durum.step)}")
            except Exception as hata:
                sozluk = serialization.msgpack_restore(ham)
                durum = durum.replace(params=serialization.from_state_dict(durum.params, sozluk["params"]),
                                      step=int(sozluk["step"]))
                yeniden_isinma = int(durum.step)
                log(f"devam: {ckler[-1]} eski biçimde ({type(hata).__name__}); yalnız parametreler yüklendi, "
                    f"adım {yeniden_isinma}, optimizasyon durumu sıfırdan (kısa ısınmayla)")
            for ad in ("gunluk.csv", "ara_degerlendirme.csv"):     # önceki oturumların günlükleri sürsün
                eski = os.path.join(os.path.dirname(ckler[-1]), ad)
                if os.path.exists(eski) and not os.path.exists(f"{a.cikis}/{ad}"):
                    shutil.copy(eski, f"{a.cikis}/{ad}")
        else:
            log("devam istendi ama kontrol noktası bulunamadı; sıfırdan başlıyor")
    json.dump(dict(vars(a), cfg=cfg, n_param=n_param, vocab=V, diller=veri.diller, kovalar=KOVALAR, max_token=MAX_TOKEN,
                   tekrar_ust=TEKRAR_UST, batch=veri.B, cihaz=ncihaz),
              open(f"{a.cikis}/ayar.json", "w"), indent=1)

    ag = Mesh(np.array(jax.devices()), ("veri",))
    tek = NamedSharding(ag, P())
    parca = NamedSharding(ag, P("veri"))
    durum = jax.device_put(durum, tek)
    anahtar = jax.random.PRNGKey(a.tohum + 1)

    def adim_fn(durum, kaynak, cozucu, hedef, lr):
        rng = jax.random.fold_in(anahtar, durum.step)

        def f(p):
            logits = model.apply({"params": p}, kaynak, cozucu, True, rngs={"dropout": rng})
            l, nll, n = kayip_hesapla(logits, hedef, 0.1)
            return l / n, (nll, n)
        (l, (nll, n)), g = jax.value_and_grad(f, has_aux=True)(durum.params)
        guncelleme, opt_durum = durum.tx.update(g, durum.opt_state, durum.params)
        guncelleme = jax.tree_util.tree_map(lambda u: -lr * u, guncelleme)
        durum = durum.replace(step=durum.step + 1, params=optax.apply_updates(durum.params, guncelleme),
                              opt_state=opt_durum)
        return durum, dict(kayip=l, nll=nll / n, n=n, gnorm=optax.global_norm(g))

    adim_j = jax.jit(adim_fn, in_shardings=(tek, parca, parca, parca, tek), out_shardings=(tek, tek), donate_argnums=0)

    @jax.jit
    def deger_fn(params, kaynak, cozucu, hedef):
        _, nll, n = kayip_hesapla(model.apply({"params": params}, kaynak, cozucu, False), hedef, 0.0)
        return nll, n

    @functools.partial(jax.jit, static_argnums=3)
    def cevir_fn(params, kaynak, etiket_, T):
        """Açgözlü çözme; batch'teki tüm cümleler </s> üretince erken durur."""
        bellek, bm = model.apply({"params": params}, kaynak, method=Mintaka.kodla)
        B = kaynak.shape[0]
        tok = jnp.zeros((B, T), jnp.int32).at[:, 0].set(etiket_)

        def kosul(s):
            t, _, bitti = s
            return (t < T - 1) & ~jnp.all(bitti)

        def govde(s):
            t, tok, bitti = s
            h = model.apply({"params": params}, tok, bellek, bm, method=Mintaka.gizli)
            sonraki = jnp.argmax(model.apply({"params": params}, h[:, t], method=Mintaka.cikti), -1).astype(jnp.int32)
            sonraki = jnp.where(bitti, PAD, sonraki)
            return t + 1, tok.at[:, t + 1].set(sonraki), bitti | (sonraki == EOS)
        return jax.lax.while_loop(kosul, govde, (0, tok, jnp.zeros((B,), bool)))[1]

    def doldur(dizi, B):
        """batch'i B satıra tamamlar (boş satırlar kayba ve çeviriye girmez)."""
        ek = (-len(dizi)) % B
        return np.concatenate([dizi, np.zeros((ek,) + dizi.shape[1:], dizi.dtype)]) if ek else dizi

    def kodla_cumleler(cumleler, L):
        out = np.zeros((len(cumleler), L), np.int32)
        for i, ids in enumerate(sp.encode(cumleler)):
            ids = ids[:L - 1] + [EOS]
            out[i, :len(ids)] = ids
        return out

    def cevir_coklu(isler, B=512):
        """isler: [(cümle, hedef dil)]. Uzunluğa göre sıralar, benzer uzunlukları birlikte çözer; sırayı korur."""
        B = max(ncihaz, B // ncihaz * ncihaz)
        ids = sp.encode([c for c, _ in isler])
        sira = sorted(range(len(isler)), key=lambda i: len(ids[i]))
        sonuc = [""] * len(isler)
        for i in range(0, len(sira), B):
            grup = sira[i:i + B]
            Ls = kova_sec(max(len(ids[j]) for j in grup) + 1, CEVIRI_KOVALARI)
            k = np.zeros((B, Ls), np.int32)
            et = np.zeros((B,), np.int32)
            for r, j in enumerate(grup):
                t = ids[j][:Ls - 1] + [EOS]
                k[r, :len(t)] = t
                et[r] = etiket[isler[j][1]]
            T = min(2 * Ls, CEVIRI_KOVALARI[-1])
            tok = np.asarray(cevir_fn(durum.params, jax.device_put(k, parca), jax.device_put(et, parca), T))
            for r, j in enumerate(grup):
                cikti = []
                for t in tok[r, 1:]:
                    if t in (EOS, PAD):
                        break
                    cikti.append(int(t))
                sonuc[j] = son_isle(sp.decode(cikti), isler[j][1])
        return sonuc

    def chrf_coklu(yonler, bolum, n):
        """Birden çok yönü tek seferde çevirir. Dönüş: {(k, h): (chrF++, normal chrF++, [(kaynak, çeviri, referans)])}.
        chrF++ ham referansla (yayınlanan NLLB sayılarıyla karşılaştırılabilir); normal chrF++ iki taraf da normal() ile
        (tokenizer'ın sildiği ZWNJ/ZWSP, NFKC farkları gibi yazım ayrıntılarını saymaz)."""
        isler, dilim = [], {}
        for k, h in yonler:
            kay = flores[k][bolum][:n]
            dilim[(k, h)] = (len(isler), len(isler) + len(kay))
            isler += [(c, h) for c in kay]
        hip = cevir_coklu(isler)
        sonuc = {}
        for (k, h), (b, s) in dilim.items():
            kay, ref = flores[k][bolum][:n], flores[h][bolum][:n]
            sonuc[(k, h)] = (sacrebleu.corpus_chrf(hip[b:s], [ref], word_order=2).score,
                             sacrebleu.corpus_chrf([normal(x) for x in hip[b:s]], [[normal(x) for x in ref]], word_order=2).score,
                             list(zip(kay, hip[b:s], ref)))
        return sonuc

    dev_diller = [d for d in ["tur_Latn", "deu_Latn", "cmn_Hani", "hin_Deva", "arb_Arab", "rus_Cyrl", "swh_Latn",
                              "yor_Latn", "jpn_Jpan", "amh_Ethi", "tir_Ethi", "fra_Latn"] if d in flores]
    if not dev_diller:
        dev_diller = [d for d in veri.diller if d in flores][:12]

    def dev_kaybi():
        """FLORES dev'in ilk 256 cümlesinde token başına NLL; parça parça (sözlük 64K, logits büyük)."""
        top, say = 0.0, 0.0
        for d in dev_diller:
            for k, h in ((d, "eng_Latn"), ("eng_Latn", d)):
                ks, hs = sp.encode(flores[k][0][:256]), sp.encode(flores[h][0][:256])
                L = kova_sec(max(map(len, ks + hs)) + 1, CEVIRI_KOVALARI)
                kay, hed = kodla_cumleler(flores[k][0][:256], L), kodla_cumleler(flores[h][0][:256], L)
                coz = np.concatenate([np.full((len(hed), 1), etiket[h], np.int32), hed[:, :-1]], 1)
                B = max(ncihaz, (8192 // L) // ncihaz * ncihaz)
                for i in range(0, len(kay), B):
                    nll, n = deger_fn(durum.params, *(jax.device_put(doldur(x[i:i + B], B), parca) for x in (kay, coz, hed)))
                    top += float(nll); say += float(n)
        return top / max(say, 1)

    # --- eğitim döngüsü
    bitis = T0 + a.saat * 3600 - a.son_degerlendirme_dk * 60
    son_sinir = T0 + a.saat * 3600 - 3 * 60           # son değerlendirme en geç burada biter
    egitim_bas = time.time()
    sogutma_bas = bitis - a.sogutma * max(bitis - egitim_bas, 0)
    adim = int(durum.step)
    ilk_adim = adim

    def lr_hesapla(adim, simdi):
        s = adim + 1
        lr = a.lr * min(s / a.isinma, math.sqrt(a.isinma / s))
        if yeniden_isinma is not None:
            lr *= min(1.0, (s - yeniden_isinma) / 1000)
        if a.sogutma > 0 and simdi > sogutma_bas:
            lr *= max(0.0, (bitis - simdi) / max(bitis - sogutma_bas, 1e-6))
        return lr

    akis = veri.akis()
    gunluk = open(f"{a.cikis}/gunluk.csv", "a", newline="")
    gw = csv.writer(gunluk)
    if gunluk.tell() == 0:
        gw.writerow(["adim", "dakika", "kayip", "nll", "lr", "gnorm", "hedef_token_sn", "dolgu_verimi", "sanal_donem"])
    ara = open(f"{a.cikis}/ara_degerlendirme.csv", "a", newline="")
    aw = csv.writer(ara)
    if ara.tell() == 0:
        aw.writerow(["adim", "dakika", "dev_nll"] + [f"{k}>{h}" for k, h in ARA_YONLER])

    def kaydet(ad="ckpt.msgpack"):
        with open(f"{a.cikis}/{ad}.tmp", "wb") as h:
            h.write(serialization.to_bytes(jax.device_get(durum)))
        os.replace(f"{a.cikis}/{ad}.tmp", f"{a.cikis}/{ad}")
        log(f"kontrol noktası kaydedildi: {ad} (adım {int(durum.step)})")

    son_ara_adim = [None]

    def ara_degerlendir():
        if son_ara_adim[0] == adim:
            return
        son_ara_adim[0] = adim
        dn = dev_kaybi() if flores else float("nan")
        yonler = [(k, h) for k, h in ARA_YONLER if k in flores and h in flores]
        sk = chrf_coklu(yonler, 0, 100) if yonler else {}
        skorlar = [sk[y][0] if y in sk else float("nan") for y in ARA_YONLER]
        aw.writerow([adim, round((time.time() - T0) / 60, 1), round(dn, 4)] + [round(s, 2) for s in skorlar])
        ara.flush()
        log(f"ARA adım {adim}: dev nll {dn:.3f}; chrF++ " +
            ", ".join(f"{k[:3]}>{h[:3]} {s:.1f}" for (k, h), s in zip(ARA_YONLER, skorlar)))

    log(f"eğitim başlıyor (adım {adim}); soğuma {(sogutma_bas - T0) / 3600:.2f}. saatte, bitiş {(bitis - T0) / 3600:.2f}. saatte")
    son_ckpt = son_ara = time.time()
    t_blok, m_blok, dolgulu_blok = time.time(), [], 0
    ornek_say, ana_kaydedildi = 0, a.sogutma <= 0
    while True:
        simdi = time.time()
        if simdi >= bitis:
            break
        if not ana_kaydedildi and simdi >= sogutma_bas:
            kaydet("ckpt_ana.msgpack")      # soğuma öncesi hali: sonraki oturum buradan sürer
            ana_kaydedildi = True
        lr = lr_hesapla(adim, simdi)
        kaynak, cozucu, hedef = next(akis)
        durum, m = adim_j(durum, *(jax.device_put(x, parca) for x in (kaynak, cozucu, hedef)), np.float32(lr))
        if adim == ilk_adim:
            log(f"ilk adım derlendi, kayıp {float(m['kayip']):.3f}")
            t_blok = time.time()
        adim += 1
        ornek_say += len(kaynak)
        dolgulu_blok += hedef.size
        m_blok.append(m)
        if adim % a.log_adim == 0:
            m_blok = jax.device_get(m_blok)
            tok = sum(float(x["n"]) for x in m_blok)
            sure = max(time.time() - t_blok, 1e-6)
            kay = np.mean([float(x["kayip"]) for x in m_blok])
            nll = np.mean([float(x["nll"]) for x in m_blok])
            gn = np.mean([float(x["gnorm"]) for x in m_blok])
            donem = ornek_say / len(veri.dil)
            gw.writerow([adim, round((time.time() - T0) / 60, 1), round(kay, 4), round(nll, 4), f"{lr:.2e}", round(gn, 3),
                         int(tok / sure), round(tok / max(dolgulu_blok, 1), 3), round(donem, 3)])
            gunluk.flush()
            log(f"adım {adim}: kayıp {kay:.3f} nll {nll:.3f} lr {lr:.2e} gnorm {gn:.2f} {tok / sure:,.0f} hedef token/sn "
                f"(dolgu verimi %{100 * tok / max(dolgulu_blok, 1):.0f}), bu oturumda {donem:.2f} sanal dönem")
            t_blok, m_blok, dolgulu_blok = time.time(), [], 0
        mola = time.time()
        if time.time() - son_ara > a.ara_dk * 60 and time.time() < sogutma_bas:   # soğumada ara ölçüm yok
            ara_degerlendir()
            son_ara = time.time()
        if time.time() - son_ckpt > a.ckpt_dk * 60:
            kaydet()
            son_ckpt = time.time()
        t_blok += time.time() - mola          # ölçüm/kayıt süresi hıza sayılmasın

    log("eğitim süresi doldu")
    if not ana_kaydedildi:                   # soğumaya hiç girilmediyse (çok kısa oturum) devam noktası = son hal
        kaydet("ckpt_ana.msgpack")
    kaydet()
    with open(f"{a.cikis}/model_bf16.msgpack", "wb") as h:     # çıkarım için yalnız parametreler (~175 MB)
        h.write(serialization.to_bytes(jax.tree_util.tree_map(lambda x: np.asarray(x, jnp.bfloat16),
                                                              jax.device_get(durum.params))))
    if flores:
        ara_degerlendir()
        satirlar, ornekler, yarim = [], [], False
        yonler = [(k, h) for d in veri.diller if d in flores and d != "eng_Latn" for k, h in ((d, "eng_Latn"), ("eng_Latn", d))]
        yonler += [(k, h) for k, h in SIFIR_ATIS if k in flores and h in flores]
        t_son = time.time()
        for i in range(0, len(yonler), 16):          # 16'şar yön; süre biterse kalanlar atlanır
            parca_suresi = (time.time() - t_son) / (i // 16) if i else 0.0
            if time.time() + parca_suresi > son_sinir:
                yarim = True
                log(f"UYARI: süre doluyor, {len(yonler) - i} yön değerlendirilmeden kaldı")
                break
            for (k, h), (s, sn, orn) in chrf_coklu(yonler[i:i + 16], 1, a.son_cumle).items():
                satirlar.append((k, h, round(s, 2), round(sn, 2), len(orn)))
                tur = " sıfır-atış" if "eng_Latn" not in (k, h) else ""
                ornekler += [f"[{k}>{h}{tur}]\n  kaynak: {x}\n  çeviri: {y}\n  referans: {z}\n" for x, y, z in orn[:3]]
            with open(f"{a.cikis}/flores_chrf.csv", "w", newline="") as h:
                w = csv.writer(h)
                w.writerow(["kaynak", "hedef", "chrf++", "chrf++_normal", "cumle"])
                w.writerows(satirlar)
        open(f"{a.cikis}/ornek_ceviriler.txt", "w").write("\n".join(ornekler))
        x2e = [s for k, h, s, _, _ in satirlar if h == "eng_Latn"]
        e2x = [s for k, h, s, _, _ in satirlar if k == "eng_Latn"]
        sifir = [s for k, h, s, _, _ in satirlar if "eng_Latn" not in (k, h)]
        e2x_n = [sn for k, h, _, sn, _ in satirlar if k == "eng_Latn"]
        ort = lambda l: round(float(np.mean(l)), 2) if l else None
        ozet = dict(adim=adim, bu_oturumda_sanal_donem=round(ornek_say / len(veri.dil), 3), dakika=round((time.time() - T0) / 60, 1),
                    devtest_cumle=a.son_cumle, x_ing_ort=ort(x2e), ing_x_ort=ort(e2x), ing_x_normal_ort=ort(e2x_n),
                    sifir_atis_ort=ort(sifir),
                    yon_sayisi=len(satirlar), yarim=yarim)
        json.dump(ozet, open(f"{a.cikis}/ozet.json", "w"), indent=1)
        log(f"FLORES devtest ({a.son_cumle} cümle) ort. chrF++: X→İng {ozet['x_ing_ort']}, İng→X {ozet['ing_x_ort']}, "
            f"sıfır-atış {ozet['sifir_atis_ort']}")
    log("BİTTİ")


if __name__ == "__main__":
    main()
