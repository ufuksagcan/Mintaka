# mintaka_egit.py'yi Kaggle'a TPU v5e-8 notebook'u olarak gönderir ve başlatır. (Script türündeki kernel TPU istense de
# CPU'da açıldı; notebook türü + notebook meta verisindeki accelerator alanı TPU'yu garanti eder.)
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
# Not: ilk "mintaka-egitim" kernel'i CPU docker imajına sabitlendi ve TPU seçilse de CPU'da açıldı; bu yüzden yeni ad.
TABAN = "mintaka-tpu-egitim"
AD = TABAN if oturum == 1 else f"{TABAN}-{oturum}"
onceki = None if oturum == 1 else (TABAN if oturum == 2 else f"{TABAN}-{oturum - 1}")

d = f"{KOK}/kaggle_kernels/{AD}"
os.makedirs(d, exist_ok=True)
kod = open(f"{KOK}/egitim/mintaka_egit.py", encoding="utf-8").read()
if onceki:   # Kaggle script'i argüman almaz: varsayılanı değiştir
    kod = kod.replace('ap.add_argument("--devam", action="store_true"', 'ap.add_argument("--devam", action="store_false"')
hucreler = [
    "import os, glob, subprocess, sys\n"
    "print('cihaz dosyaları:', glob.glob('/dev/accel*') + glob.glob('/dev/vfio/*'), '| CPU:', os.cpu_count())\n"
    "print({k: v for k, v in os.environ.items() if 'TPU' in k})",
    "open('/tmp/mintaka_egit.py', 'w', encoding='utf-8').write(KOD)\n"
    "p = subprocess.Popen([sys.executable, '-u', '/tmp/mintaka_egit.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
    "for satir in p.stdout:\n    print(satir, end='', flush=True)\n"
    "assert p.wait() == 0, f'eğitim hata ile bitti: {p.returncode}'",
]
hucreler[1] = "KOD = " + json.dumps(kod, ensure_ascii=False) + "\n" + hucreler[1]
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": h} for h in hucreler],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "tpuV5e8", "isInternetEnabled": True, "isGpuEnabled": False,
                              "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
for eski in os.listdir(d):
    os.remove(f"{d}/{eski}")
json.dump(nb, open(f"{d}/{AD}.ipynb", "w", encoding="utf-8"), ensure_ascii=False)
kaynaklar = [f"{KULLANICI}/mintaka-veri-temizlik-{i}" for i in range(1, 6)] + [f"{KULLANICI}/mintaka-tokenizer"]
if onceki:
    kaynaklar.append(f"{KULLANICI}/{onceki}")
json.dump({"id": f"{KULLANICI}/{AD}", "title": AD, "code_file": f"{AD}.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": True,
           "machine_shape": "TpuV5E8", "enable_internet": True, "dataset_sources": [], "competition_sources": [],
           "kernel_sources": kaynaklar, "docker_image_pinning_type": "latest"},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("hazır:", d)
if "--gonder" in sys.argv:
    r = subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-800:])
    print(f"https://www.kaggle.com/code/{KULLANICI}/{AD}")
