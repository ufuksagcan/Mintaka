# mintaka_egit.py'yi Kaggle'a TPU v5e-8 script'i olarak gönderir ve başlatır.
# Girdi (kernel_sources): 5 temizlik notebook'unun Output'u (paralel veri) + mintaka-tokenizer Output'u (64K model).
# Çıktı: notebook'un Output'unda mintaka_egitim/ (ckpt.msgpack, gunluk.csv, flores_chrf.csv, ...).
#
#   python egitim/kaggle_gonder.py                         # yalnızca kaggle_kernels/mintaka-egitim/ klasörünü hazırlar
#   python egitim/kaggle_gonder.py --gonder                # ayrıca Kaggle'a gönderip başlatır (KAGGLE_API_TOKEN gerekir)
#   python egitim/kaggle_gonder.py --gonder --devam N      # N. oturum: mintaka-egitim-(N-1) Output'undaki kontrol noktasından sürer
import json, os, shutil, subprocess, sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KULLANICI = os.environ.get("KAGGLE_USERNAME", "ufuksacan")
oturum = int(sys.argv[sys.argv.index("--devam") + 1]) if "--devam" in sys.argv else 1
AD = "mintaka-egitim" if oturum == 1 else f"mintaka-egitim-{oturum}"
onceki = None if oturum == 1 else ("mintaka-egitim" if oturum == 2 else f"mintaka-egitim-{oturum - 1}")

d = f"{KOK}/kaggle_kernels/{AD}"
os.makedirs(d, exist_ok=True)
kod = open(f"{KOK}/egitim/mintaka_egit.py", encoding="utf-8").read()
if onceki:   # Kaggle script'i argüman almaz: varsayılanı değiştir
    kod = kod.replace('ap.add_argument("--devam", action="store_true"', 'ap.add_argument("--devam", action="store_false"')
open(f"{d}/{AD}.py", "w", encoding="utf-8").write(kod)
kaynaklar = [f"{KULLANICI}/mintaka-veri-temizlik-{i}" for i in range(1, 6)] + [f"{KULLANICI}/mintaka-tokenizer"]
if onceki:
    kaynaklar.append(f"{KULLANICI}/{onceki}")
json.dump({"id": f"{KULLANICI}/{AD}", "title": AD, "code_file": f"{AD}.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": True,
           "machine_shape": "TpuV5E8", "enable_internet": True, "dataset_sources": [], "competition_sources": [],
           "kernel_sources": kaynaklar},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("hazır:", d)
if "--gonder" in sys.argv:
    r = subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-800:])
    print(f"https://www.kaggle.com/code/{KULLANICI}/{AD}")
