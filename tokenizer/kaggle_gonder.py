# mintaka_tokenizer.py'yi Kaggle'a CPU script'i olarak gönderir ve başlatır.
# Girdi: mintaka-veri-temizlik-1..5 notebook'larının Output'u (kernel_sources), /kaggle/input altına bağlanır.
# Çıktı: notebook'un Output'unda mintaka_tokenizer/ (sonraki eğitim notebook'u bunu kernel_sources ile okur).
#
#   python tokenizer/kaggle_gonder.py            # yalnızca kaggle_kernels/mintaka-tokenizer/ klasörünü hazırlar
#   python tokenizer/kaggle_gonder.py --gonder   # ayrıca Kaggle'a gönderip başlatır (KAGGLE_API_TOKEN gerekir)
import json, os, shutil, subprocess, sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KULLANICI = os.environ.get("KAGGLE_USERNAME", "ufuksacan")
AD = "mintaka-tokenizer"

d = f"{KOK}/kaggle_kernels/{AD}"
os.makedirs(d, exist_ok=True)
shutil.copy(f"{KOK}/tokenizer/mintaka_tokenizer.py", f"{d}/{AD}.py")
json.dump({"id": f"{KULLANICI}/{AD}", "title": AD, "code_file": f"{AD}.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
           "enable_internet": True, "dataset_sources": [], "competition_sources": [],
           "kernel_sources": [f"{KULLANICI}/mintaka-veri-temizlik-{i}" for i in range(1, 6)]},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("hazır:", d)
if "--gonder" in sys.argv:
    r = subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-800:])
    print(f"https://www.kaggle.com/code/{KULLANICI}/{AD}")
