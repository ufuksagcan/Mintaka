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
