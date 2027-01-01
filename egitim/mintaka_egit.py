# Mintaka çeviri modeli eğitimi (JAX/Flax, Kaggle TPU v5e-8 için; CPU/GPU'da da çalışır).
#
# Akış:
#   1. Temiz paralel veri (mintaka-veri-temizlik-1..5 Output'u, paralel/eng_Latn-*.tsv.gz) 64K tokenizer ile
#      tokenlanır (çok çekirdekli, birkaç dakika; /tmp'ye yazılır, Output'a girmez).
#   2. Kodlayıcı-çözücü Transformer (derin kodlayıcı, sığ çözücü) sıfırdan eğitilir. Her çift iki yönde kullanılır:
#      X→İngilizce ve İngilizce→X. Kaynak dil verilmez (model kendisi anlar); çözücü hedef dil etiketiyle başlar
#      (<tur_Latn> gibi). Diller sıcaklıkla örneklenir (p ∝ n^(1/T)), küçük diller öne çekilir.
#   3. Belirli aralıklarla FLORES-200 dev kaybı ve birkaç yönde chrF++; oturum sonunda 110 dilin hepsinde
#      İngilizce↔X chrF++ (FLORES-200 devtest) ve birkaç sıfır-atış (İngilizcesiz) yön ölçülür.
#   4. Süre dolmadan kontrol noktası (ckpt.msgpack) ve raporlar Output'a yazılır. --devam ile sonraki oturum
#      önceki Output'taki kontrol noktasından sürer.
#
# Çıktı (--cikis, varsayılan /kaggle/working/mintaka_egitim):
#   ckpt.msgpack, ayar.json, gunluk.csv (adım adım kayıp), ara_degerlendirme.csv, flores_chrf.csv, ornek_ceviriler.txt
#
# Yerel küçük deneme:  python egitim/mintaka_egit.py --giris <veri> --tokenizer <mintaka_64k.model> --boyut test --saat 0.05
import argparse, csv, glob, gzip, json, math, os, queue, re, subprocess, sys, tarfile, threading, time
from multiprocessing import Pool

import numpy as np

PAD, UNK, BOS, EOS = 0, 1, 2, 3
MAX_TOKEN = 127                       # bir taraf en fazla 127 token; +</s> ya da +etiket ile 128'e sığar
KOVALAR = (32, 64, 128)               # dizi uzunluğu kovaları (her biri bir kez derlenir)
BOYUTLAR = {
    # d: gizli boyut, h: başlık, ff: ileri besleme, enc/dec: katman sayısı. Sözlük 64K, gömme paylaşımlı.
    "S": dict(d=512, h=8, ff=2048, enc=8, dec=2),
    "M": dict(d=512, h=8, ff=2048, enc=12, dec=4),
    "L": dict(d=1024, h=16, ff=4096, enc=12, dec=4),
    "test": dict(d=64, h=4, ff=128, enc=2, dec=1),
}
FLORES_AD = {"cmn_Hani": "zho_Hans", "yue_Hani": "yue_Hant"}      # bizim kod -> FLORES-200 dosya adı
ARA_YONLER = [("eng_Latn", "tur_Latn"), ("tur_Latn", "eng_Latn"), ("eng_Latn", "cmn_Hani"),
              ("hin_Deva", "eng_Latn"), ("eng_Latn", "swh_Latn"), ("yor_Latn", "eng_Latn")]
SIFIR_ATIS = [("tur_Latn", "deu_Latn"), ("fra_Latn", "spa_Latn"), ("rus_Cyrl", "ukr_Cyrl"), ("hin_Deva", "ben_Beng")]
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


# ----------------------------------------------------------------------------------------------- veri
def tokenle(is_):
    yol, model, cikis = is_
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=model)
    kod = os.path.basename(yol)[len("eng_Latn-"):-len(".tsv.gz")]
    en, xx = [], []
    with gzip.open(yol, "rt", encoding="utf-8") as h:
        for s in h:
            p = s.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0].strip() and p[1].strip():
                en.append(p[0].strip())
                xx.append(p[1].strip())
    e_ids, x_ids = [], []
    for i in range(0, len(en), 20000):
        e_ids += sp.encode(en[i:i + 20000])
        x_ids += sp.encode(xx[i:i + 20000])
    tut = [i for i in range(len(en)) if 1 <= len(e_ids[i]) <= MAX_TOKEN and 1 <= len(x_ids[i]) <= MAX_TOKEN]
    np.savez(f"{cikis}/{kod}.npz",
             x=np.fromiter((t for i in tut for t in x_ids[i]), dtype=np.uint16),
             xl=np.array([len(x_ids[i]) for i in tut], dtype=np.uint8),
             e=np.fromiter((t for i in tut for t in e_ids[i]), dtype=np.uint16),
             el=np.array([len(e_ids[i]) for i in tut], dtype=np.uint8))
    return kod, len(en), len(tut)


def veriyi_tokenle(giris, model, klasor):
    os.makedirs(klasor, exist_ok=True)
    dosyalar = sorted(set(bul(giris, "paralel/eng_Latn-*.tsv.gz")), key=os.path.getsize, reverse=True)
    yapilacak = [d for d in dosyalar
                 if not os.path.exists(f"{klasor}/{os.path.basename(d)[len('eng_Latn-'):-len('.tsv.gz')]}.npz")]
    log(f"{len(dosyalar)} paralel dosya, {len(yapilacak)} tanesi tokenlanacak ({os.cpu_count()} çekirdek)")
    with Pool(min(os.cpu_count(), 64)) as havuz:
        for kod, n, tut in havuz.imap_unordered(tokenle, [(d, model, klasor) for d in yapilacak]):
            log(f"  {kod}: {tut:,}/{n:,} çift")


class Veri:
    """Tüm diller tek düz dizide; her örnek (dil, X aralığı, İngilizce aralığı). Sanal dönem = dil sıcaklığıyla örneklem."""

    def __init__(self, klasor, etiket_id, sicaklik, batch_token, tohum):
        self.diller = sorted(os.path.basename(y)[:-4] for y in glob.glob(f"{klasor}/*.npz"))
        xs, es, xls, els, dil = [], [], [], [], []
        for i, kod in enumerate(self.diller):
            z = np.load(f"{klasor}/{kod}.npz")
            xs.append(z["x"]); es.append(z["e"]); xls.append(z["xl"]); els.append(z["el"])
            dil.append(np.full(len(z["xl"]), i, np.int16))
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
        w = self.sayi.astype(np.float64) ** (1.0 / sicaklik)
        self.p = w / w.sum()
        self.batch_token = batch_token
        self.rng = np.random.default_rng(tohum)
        log(f"veri: {len(self.diller)} dil, {len(self.dil):,} çift, {self.x.size + self.e.size:,} token; "
            f"kova payı {np.bincount(self.kova, minlength=3) / len(self.kova)}")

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
            sec = self.rng.permutation(n)[:k] if k <= n else self.rng.integers(0, n, k)
            parca.append(self.bas[i] + sec)
        idx = np.concatenate(parca)
        kova = self.kova[idx]
        batchler = []
        for j, L in enumerate(KOVALAR):
            s = idx[kova == j]
            self.rng.shuffle(s)
            B = self.batch_token // L
            batchler += [(L, s[i:i + B]) for i in range(0, len(s) - B + 1, B)]
        for o in self.rng.permutation(len(batchler)):
            yield batchler[o]

    def akis(self, kuyruk_boyu=16):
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
            urllib.request.urlretrieve(url, yol)
        veri = {}
        with tarfile.open(yol) as t:
            for uye in t.getmembers():
                m = re.search(r"/(dev|devtest)/([A-Za-z]{3}_[A-Za-z]{4})\.(dev|devtest)$", uye.name)
                if m and uye.isfile():
                    veri[(m.group(1), m.group(2))] = t.extractfile(uye).read().decode("utf-8").splitlines()
        sonuc = {}
        for k in set(diller) | {"eng_Latn"}:
            f = FLORES_AD.get(k, k)
            if ("dev", f) in veri:
                sonuc[k] = (veri[("dev", f)], veri[("devtest", f)])
        log(f"FLORES-200: {len(sonuc)} dil")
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
        p: float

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
        p: float

        @nn.compact
        def __call__(self, x, egitim):
            x = jax.nn.gelu(nn.Dense(self.ff, dtype=bf)(x))
            x = nn.Dropout(self.p)(x, deterministic=not egitim)
            return nn.Dense(self.d, dtype=bf)(x)

    class Katman(nn.Module):
        d: int
        h: int
        ff: int
        p: float
        capraz: bool

        @nn.compact
        def __call__(self, x, maske, bellek, bellek_maske, egitim):
            dr = lambda y: nn.Dropout(self.p)(y, deterministic=not egitim)
            y = nn.RMSNorm(dtype=bf)(x)
            x = x + dr(Dikkat(self.d, self.h, self.p, name="oz")(y, y, maske, egitim))
            if self.capraz:
                y = nn.RMSNorm(dtype=bf)(x)
                x = x + dr(Dikkat(self.d, self.h, self.p, name="capraz")(y, bellek, bellek_maske, egitim))
            return x + dr(FFN(self.d, self.ff, self.p)(nn.RMSNorm(dtype=bf)(x), egitim))

    class Mintaka(nn.Module):
        vocab: int
        d: int
        h: int
        ff: int
        enc: int
        dec: int
        p: float = 0.1

        def setup(self):
            self.gom = nn.Embed(self.vocab, self.d, dtype=bf, embedding_init=nn.initializers.normal(self.d ** -0.5))
            self.kod_k = [Katman(self.d, self.h, self.ff, self.p, False) for _ in range(self.enc)]
            self.coz_k = [Katman(self.d, self.h, self.ff, self.p, True) for _ in range(self.dec)]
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
    ap.add_argument("--son_degerlendirme_dk", type=float, default=35, help="sona ayrılan süre (değerlendirme + kayıt)")
    ap.add_argument("--batch_token", type=int, default=65536, help="adım başına (dolgulu) hedef token")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--isinma", type=int, default=4000)
    ap.add_argument("--sicaklik", type=float, default=3.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ara_adim", type=int, default=5000, help="ara değerlendirme sıklığı")
    ap.add_argument("--ckpt_dk", type=float, default=60, help="kontrol noktası sıklığı (dakika)")
    ap.add_argument("--son_cumle", type=int, default=200, help="son değerlendirmede yön başına FLORES devtest cümlesi")
    ap.add_argument("--devam", action="store_true", help="girişteki ckpt.msgpack'ten devam et")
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
    model_yolu = a.tokenizer or next(bul(a.giris, "mintaka_64k.model"))
    veriyi_tokenle(a.giris, model_yolu, f"{a.gecici}/token")      # TPU başlatılmadan önce (fork güvenli olsun)
    log("cihazlar:", jax.devices())
    sp = spm.SentencePieceProcessor(model_file=model_yolu)
    V = sp.get_piece_size()
    etiket = {p[1:-1]: sp.piece_to_id(p) for p in (sp.id_to_piece(i) for i in range(4, 400))
              if re.fullmatch(r"<[a-z]{3}_[A-Za-z]{4}>", p)}

    veri = Veri(f"{a.gecici}/token", etiket, a.sicaklik, a.batch_token, a.tohum + int(time.time()) % 1000)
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
    model = Mintaka(vocab=V, p=a.dropout, **cfg)
    ornek = jnp.ones((2, 32), jnp.int32)
    params = jax.jit(model.init)(jax.random.PRNGKey(a.tohum), ornek, ornek)["params"]
    n_param = sum(x.size for x in jax.tree_util.tree_leaves(params))
    n_gom = V * cfg["d"]
    log(f"Mintaka-{a.boyut}: {n_param / 1e6:.1f}M parametre (gömme {n_gom / 1e6:.1f}M, geri kalan {(n_param - n_gom) / 1e6:.1f}M)")

    def takvim(adim):
        adim = jnp.maximum(adim, 1).astype(jnp.float32)
        return a.lr * jnp.minimum(adim / a.isinma, jnp.sqrt(a.isinma / adim))

    bozunma = lambda p: jax.tree_util.tree_map(lambda x: x.ndim > 1, p)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(takvim, b1=0.9, b2=0.98, eps=1e-8, weight_decay=0.01, mask=bozunma))
    durum = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=opt)
    if a.devam:
        ckler = sorted(bul(a.giris, "ckpt.msgpack"), key=os.path.getmtime)
        if ckler:
            durum = serialization.from_bytes(durum, open(ckler[-1], "rb").read())
            log(f"devam: {ckler[-1]}, adım {int(durum.step)}")
        else:
            log("devam istendi ama kontrol noktası bulunamadı; sıfırdan başlıyor")
    json.dump(dict(vars(a), cfg=cfg, n_param=n_param, vocab=V, diller=veri.diller), open(f"{a.cikis}/ayar.json", "w"), indent=1)

    ag = Mesh(np.array(jax.devices()), ("veri",))
    tek = NamedSharding(ag, P())
    parca = NamedSharding(ag, P("veri"))
    ncihaz = len(jax.devices())
    durum = jax.device_put(durum, tek)
    anahtar = jax.random.PRNGKey(a.tohum + 1)

    def adim_fn(durum, kaynak, cozucu, hedef):
        rng = jax.random.fold_in(anahtar, durum.step)

        def f(p):
            logits = model.apply({"params": p}, kaynak, cozucu, True, rngs={"dropout": rng})
            l, nll, n = kayip_hesapla(logits, hedef, 0.1)
            return l / n, (nll, n)
        (l, (nll, n)), g = jax.value_and_grad(f, has_aux=True)(durum.params)
        return durum.apply_gradients(grads=g), dict(kayip=l, nll=nll / n, n=n, gnorm=optax.global_norm(g))

    adim_j = jax.jit(adim_fn, in_shardings=(tek, parca, parca, parca), out_shardings=(tek, tek), donate_argnums=0)

    @jax.jit
    def deger_fn(params, kaynak, cozucu, hedef):
        _, nll, n = kayip_hesapla(model.apply({"params": params}, kaynak, cozucu, False), hedef, 0.0)
        return nll, n

    @jax.jit
    def cevir_fn(params, kaynak, etiket_):
        bellek, bm = model.apply({"params": params}, kaynak, method=Mintaka.kodla)
        B, L = kaynak.shape
        tok = jnp.zeros((B, L), jnp.int32).at[:, 0].set(etiket_)
        bitti = jnp.zeros((B,), bool)

        def adim(t, s):
            tok, bitti = s
            h = model.apply({"params": params}, tok, bellek, bm, method=Mintaka.gizli)
            sonraki = jnp.argmax(model.apply({"params": params}, h[:, t], method=Mintaka.cikti), -1).astype(jnp.int32)
            sonraki = jnp.where(bitti, PAD, sonraki)
            return tok.at[:, t + 1].set(sonraki), bitti | (sonraki == EOS)
        return jax.lax.fori_loop(0, L - 1, adim, (tok, bitti))[0]

    def doldur(dizi, B):
        """batch'i cihaz sayısına bölünür hale getirir (boş satırlar kayba ve çeviriye girmez)."""
        ek = (-len(dizi)) % B
        return np.concatenate([dizi, np.zeros((ek,) + dizi.shape[1:], dizi.dtype)]) if ek else dizi

    def kodla_cumleler(cumleler, L=128):
        out = np.zeros((len(cumleler), L), np.int32)
        for i, ids in enumerate(sp.encode(cumleler)):
            ids = ids[:L - 1] + [EOS]
            out[i, :len(ids)] = ids
        return out

    def cevir(cumleler, hedef_dil, B=256):
        B = max(ncihaz, B // ncihaz * ncihaz)
        k = kodla_cumleler(cumleler)
        sonuc = []
        for i in range(0, len(k), B):
            parca_k = doldur(k[i:i + B], B)
            et = np.full(len(parca_k), etiket[hedef_dil], np.int32)
            tok = np.asarray(cevir_fn(durum.params, jax.device_put(parca_k, parca), jax.device_put(et, parca)))
            for satir in tok[:min(B, len(k) - i)]:
                ids = []
                for t in satir[1:]:
                    if t in (EOS, PAD):
                        break
                    ids.append(int(t))
                sonuc.append(sp.decode(ids))
        return sonuc

    def chrf(kaynak_dil, hedef_dil, bolum, n):
        kay, ref = flores[kaynak_dil][bolum][:n], flores[hedef_dil][bolum][:n]
        hip = cevir(kay, hedef_dil)
        return sacrebleu.corpus_chrf(hip, [ref], word_order=2).score, list(zip(kay, hip, ref))

    dev_diller = [d for d in ["tur_Latn", "deu_Latn", "cmn_Hani", "hin_Deva", "arb_Arab", "rus_Cyrl", "swh_Latn",
                              "yor_Latn", "jpn_Jpan", "amh_Ethi", "tir_Ethi", "fra_Latn"] if d in flores]
    if not dev_diller:
        dev_diller = [d for d in veri.diller if d in flores][:12]

    def dev_kaybi():
        top, say = 0.0, 0.0
        for d in dev_diller:
            for k, h in ((d, "eng_Latn"), ("eng_Latn", d)):
                kay = kodla_cumleler(flores[k][0][:256])
                hed = kodla_cumleler(flores[h][0][:256])
                coz = np.concatenate([np.full((len(hed), 1), etiket[h], np.int32), hed[:, :-1]], 1)
                B = len(kay) + (-len(kay)) % ncihaz
                nll, n = deger_fn(durum.params, *(jax.device_put(doldur(x, B), parca) for x in (kay, coz, hed)))
                top += float(nll); say += float(n)
        return top / max(say, 1)

    # --- eğitim döngüsü
    bitis = T0 + a.saat * 3600 - a.son_degerlendirme_dk * 60
    akis = veri.akis()
    gunluk = open(f"{a.cikis}/gunluk.csv", "a", newline="")
    gw = csv.writer(gunluk)
    if gunluk.tell() == 0:
        gw.writerow(["adim", "dakika", "kayip", "nll", "lr", "gnorm", "token_sn"])
    ara = open(f"{a.cikis}/ara_degerlendirme.csv", "a", newline="")
    aw = csv.writer(ara)
    if ara.tell() == 0:
        aw.writerow(["adim", "dakika", "dev_nll"] + [f"{k}>{h}" for k, h in ARA_YONLER])

    def kaydet():
        with open(f"{a.cikis}/ckpt.msgpack.tmp", "wb") as h:
            h.write(serialization.to_bytes(jax.device_get(durum)))
        os.replace(f"{a.cikis}/ckpt.msgpack.tmp", f"{a.cikis}/ckpt.msgpack")
        log(f"kontrol noktası kaydedildi (adım {int(durum.step)})")

    def ara_degerlendir():
        dn = dev_kaybi() if flores else float("nan")
        skorlar = [chrf(k, h, 0, 100)[0] if k in flores and h in flores else float("nan") for k, h in ARA_YONLER]
        aw.writerow([int(durum.step), round((time.time() - T0) / 60, 1), round(dn, 4)] + [round(s, 2) for s in skorlar])
        ara.flush()
        log(f"ARA adım {int(durum.step)}: dev nll {dn:.3f}; chrF++ " +
            ", ".join(f"{k[:3]}>{h[:3]} {s:.1f}" for (k, h), s in zip(ARA_YONLER, skorlar)))

    log(f"eğitim başlıyor; bitiş {(bitis - T0) / 3600:.2f}. saatte")
    son_ckpt = time.time()
    t_blok, tok_blok, m_blok = time.time(), 0, []
    ilk = True
    while time.time() < bitis:
        kaynak, cozucu, hedef = next(akis)
        durum, m = adim_j(durum, *(jax.device_put(x, parca) for x in (kaynak, cozucu, hedef)))
        if ilk:
            log(f"ilk adım derlendi, kayıp {float(m['kayip']):.3f}")
            ilk = False
        m_blok.append(m)
        adim = int(durum.step)
        if adim % a.log_adim == 0:
            m_blok = jax.device_get(m_blok)
            tok = sum(float(x["n"]) for x in m_blok)
            sure = time.time() - t_blok
            kay = np.mean([float(x["kayip"]) for x in m_blok])
            nll = np.mean([float(x["nll"]) for x in m_blok])
            gn = np.mean([float(x["gnorm"]) for x in m_blok])
            lr = float(takvim(jnp.asarray(adim)))
            gw.writerow([adim, round((time.time() - T0) / 60, 1), round(kay, 4), round(nll, 4), f"{lr:.2e}", round(gn, 3), int(tok / sure)])
            gunluk.flush()
            log(f"adım {adim}: kayıp {kay:.3f} nll {nll:.3f} lr {lr:.2e} gnorm {gn:.2f} {tok / sure:,.0f} hedef token/sn")
            t_blok, m_blok = time.time(), []
        if adim % a.ara_adim == 0:
            ara_degerlendir()
        if time.time() - son_ckpt > a.ckpt_dk * 60:
            kaydet()
            son_ckpt = time.time()

    log("eğitim süresi doldu")
    kaydet()
    if flores:
        ara_degerlendir()
        satirlar, ornekler = [], []
        for d in veri.diller:
            if d not in flores or d == "eng_Latn":
                continue
            for k, h in ((d, "eng_Latn"), ("eng_Latn", d)):
                s, orn = chrf(k, h, 1, a.son_cumle)
                satirlar.append((k, h, round(s, 2)))
                ornekler += [f"[{k}>{h}]\n  kaynak: {x}\n  çeviri: {y}\n  referans: {z}\n" for x, y, z in orn[:3]]
        for k, h in SIFIR_ATIS:
            if k in flores and h in flores:
                s, orn = chrf(k, h, 1, a.son_cumle)
                satirlar.append((k, h, round(s, 2)))
                ornekler += [f"[{k}>{h} sıfır-atış]\n  kaynak: {x}\n  çeviri: {y}\n  referans: {z}\n" for x, y, z in orn[:3]]
        with open(f"{a.cikis}/flores_chrf.csv", "w", newline="") as h:
            w = csv.writer(h)
            w.writerow(["kaynak", "hedef", "chrf++"])
            w.writerows(satirlar)
        open(f"{a.cikis}/ornek_ceviriler.txt", "w").write("\n".join(ornekler))
        x2e = [s for k, h, s in satirlar if h == "eng_Latn"]
        e2x = [s for k, h, s in satirlar if k == "eng_Latn"]
        log(f"FLORES devtest ({a.son_cumle} cümle) ort. chrF++: X→İng {np.mean(x2e):.1f}, İng→X {np.mean(e2x):.1f}")
    log("BİTTİ")


if __name__ == "__main__":
    main()
