# Veri temizliği

`mintaka_temizlik.ipynb`, `veri/mintaka_veri_110.ipynb` notebook'unun indirdiği ham veriyi (`mintaka_veri/`) temizler ve sonucu `mintaka_veri/temiz/` klasörüne yazar. Ham dosyalar değişmez.

Ne yaptığı:
- **FLORES sızıntısı:** 110 dilin FLORES dev + devtest cümleleri eğitim verisinden çıkarılır, böylece test skoru şişmez.
- **Dil tanıma:** fastText tabanlı GlotLID'in tam modeliyle (`model.bin`) her cümle ve satır kontrol edilir. Ters yazılmış çiftler düzeltilir.
- **Kural süzgeçleri:** yazı sistemi, sayı tutarlılığı, kopya çeviri, tekrarlar ve sitelerde sürekli tekrarlanan kalıp satırlar.

Çalıştırma: Colab'da **CPU + Yüksek RAM** çalışma zamanı seç ve `Çalışma zamanı > Tümünü çalıştır` de. Yarıda kalırsa yeniden çalıştır: biten diller atlanır. Sonuç tablosu `temiz/rapor.csv`.

Çıktı biçimi ham veriyle aynıdır:
- `temiz/paralel/eng_Latn-<kod>.tsv.gz`: `ingilizce<TAB>x<TAB>korpus`
- `temiz/tek_dilli/<kod>.jsonl.gz`: satır başına `{"text": ...}`

## Kaggle'da çalıştırma (veri Google Drive'dayken)

Kaggle Drive'ı bağlayamaz; notebook dosyaları tek tek herkese açık bağlantıdan indirir.

1. Drive'da `mintaka_veri` klasörünü **Paylaş > Bağlantıya sahip olan herkes: Görüntüleyen** yap (iş bitince geri kapat).
2. Colab'da şu hücreyi bir kez çalıştır; Drive'a `kaggle_liste.json` yazar (dosya kimlikleri ve boyutları):

```python
from google.colab import drive; drive.mount("/content/drive")
import os, json
kok = "/content/drive/MyDrive/mintaka_veri"
liste = {}
for alt in ["paralel", "tek_dilli", "flores/dev", "flores/devtest", "temiz/paralel", "temiz/tek_dilli"]:
    d = f"{kok}/{alt}"
    if not os.path.isdir(d):
        continue
    for ad in os.listdir(d):
        if ad.endswith((".gz", ".jsonl")) or (alt.startswith("temiz/") and ad.endswith(".json")):
            y = f"{d}/{ad}"
            liste[f"{alt}/{ad}"] = {"id": os.getxattr(y, "user.drive.id").decode(), "boyut": os.path.getsize(y)}
json.dump(liste, open(f"{kok}/kaggle_liste.json", "w"))
print(len(liste), "dosya listelendi")
```

3. `kaggle_liste.json` dosyasının Drive kimliğini notebook'taki `DRIVE_LISTE_ID` ayarına yaz.
4. Kaggle'da **Internet: On**, hızlı olması için **Accelerator: TPU VM** (çok çekirdek), sonra **Save & Run All**. Çıktı notebook'un Output sekmesinde `mintaka_veri_temiz/` klasöründe.
