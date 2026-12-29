# Colab'dan çalıştırılır: Drive'daki ham veriyi ÖZEL bir Kaggle Dataset'e yükler ve temizlik
# notebook'unu Kaggle'da CPU'da (internet açık) arka planda başlatır. İş PARCA_SAYISI kadar notebook'a
# bölünür; Kaggle bunları aynı anda çalıştırır (her biri 4 çekirdek).
# Kaggle kimliği Colab Secrets'tan okunur (KAGGLE_USERNAME + KAGGLE_KEY ya da KAGGLE_API_TOKEN);
# anahtar Colab dışına çıkmaz.
#
# Colab hücresi:
#   !wget -q -O /content/kaggle_baslat.py https://raw.githubusercontent.com/ufuksagcan/Mintaka/claude/project-thread-13fmn0/temizlik/kaggle_baslat.py
#   %run /content/kaggle_baslat.py
import os, json, glob, shutil, subprocess, time

DAL = "claude/project-thread-13fmn0"
VERI_ADI = "mintaka-veri"
KERNEL_ADI = "mintaka-temizlik"
PARCA_SAYISI = 3

def calistir(komut, sessiz=False):
    r = subprocess.run(komut, shell=True, capture_output=True, text=True)
    if not sessiz:
        print((r.stdout + r.stderr).strip()[-2000:])
    return r

from google.colab import drive, userdata
drive.mount("/content/drive")
KOK = "/content/drive/MyDrive/mintaka_veri"

for ad in ["KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"]:
    try:
        os.environ[ad] = userdata.get(ad).strip()
        print("Colab secret bulundu:", ad)
    except Exception:
        pass

calistir("pip -q install -U kaggle kagglehub", sessiz=True)
import kagglehub
KULLANICI = os.environ.get("KAGGLE_USERNAME")
if not KULLANICI:
    KULLANICI = kagglehub.whoami()["username"]
print("Kaggle kullanıcısı:", KULLANICI)

# 1) Ham veriyi yerel diske kopyala (yalnızca temizliğin okuduğu dosyalar)
YEREL = f"/content/{VERI_ADI}"
t0 = time.time()
for desen in ["paralel/*.tsv.gz", "tek_dilli/*.jsonl.gz", "flores/dev/*.jsonl", "flores/devtest/*.jsonl"]:
    for kaynak in glob.glob(f"{KOK}/{desen}"):
        hedef = f"{YEREL}/{os.path.relpath(kaynak, KOK)}"
        if os.path.exists(hedef) and os.path.getsize(hedef) == os.path.getsize(kaynak):
            continue
        os.makedirs(os.path.dirname(hedef), exist_ok=True)
        shutil.copyfile(kaynak, hedef)
boyut = sum(os.path.getsize(p) for p in glob.glob(f"{YEREL}/**/*", recursive=True) if os.path.isfile(p))
print(f"Kopyalandı: {boyut/1e9:.1f} GB ({(time.time()-t0)/60:.0f} dk)")

# 2) Özel Kaggle Dataset olarak yükle (varsa yeni sürüm)
r = calistir(f"kaggle datasets status {KULLANICI}/{VERI_ADI}", sessiz=True)
if "ready" in r.stdout:
    print("Dataset zaten var, yeniden yüklenmiyor.")
else:
    json.dump({"title": VERI_ADI, "id": f"{KULLANICI}/{VERI_ADI}", "licenses": [{"name": "other"}]},
              open(f"{YEREL}/dataset-metadata.json", "w"))
    t0 = time.time()
    calistir(f"kaggle datasets create -p {YEREL} --dir-mode zip -q")
    print(f"Yüklendi ({(time.time()-t0)/60:.0f} dk). Kaggle işliyor...")
    for _ in range(180):
        r = calistir(f"kaggle datasets status {KULLANICI}/{VERI_ADI}", sessiz=True)
        if "ready" in r.stdout:
            break
        time.sleep(20)
    print("Dataset durumu:", r.stdout.strip())

# 3) Temizlik notebook'unu Kaggle'da CPU'da, PARCA_SAYISI parçaya bölerek başlat
nb_yol = "/content/mintaka_temizlik.ipynb"
calistir(f"wget -q -O {nb_yol} https://raw.githubusercontent.com/ufuksagcan/Mintaka/{DAL}/temizlik/mintaka_temizlik.ipynb")
nb_metin = open(nb_yol, encoding="utf-8").read()
assert "PARCA = (0, 1)" in nb_metin
for i in range(PARCA_SAYISI):
    ad = f"{KERNEL_ADI}-{i+1}"
    kdir = f"/content/kaggle_kernel/{ad}"
    os.makedirs(kdir, exist_ok=True)
    open(f"{kdir}/{ad}.ipynb", "w", encoding="utf-8").write(nb_metin.replace("PARCA = (0, 1)", f"PARCA = ({i}, {PARCA_SAYISI})"))
    json.dump({"id": f"{KULLANICI}/{ad}", "title": ad, "code_file": f"{ad}.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
               "dataset_sources": [f"{KULLANICI}/{VERI_ADI}"], "kernel_sources": [], "competition_sources": []},
              open(f"{kdir}/kernel-metadata.json", "w"))
    calistir(f"kaggle kernels push -p {kdir}")
time.sleep(30)
for i in range(PARCA_SAYISI):
    calistir(f"kaggle kernels status {KULLANICI}/{KERNEL_ADI}-{i+1}")
    print(f"https://www.kaggle.com/code/{KULLANICI}/{KERNEL_ADI}-{i+1}")
