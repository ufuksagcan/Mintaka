# Veri

`mintaka_veri_110.ipynb`, Mintaka'nın ilk sürümündeki 110 dilin verisini indirir. Kaggle'da ve Colab'da çalışır, iş çekirdek sayısı kadar paralel yürür.

- **Kaggle (önerilen):** notebook'u File > Import Notebook ile yükle, Internet: On, Accelerator: TPU VM v3-8 (96 çekirdek), Secrets'a `HF_TOKEN` ekle, Save Version > Save & Run All. Arka planda çalışır, çıktılar Output sekmesine düşer.
- **Colab:** [Colab'da aç](https://colab.research.google.com/github/ufuksagcan/Mintaka/blob/claude/project-thread-c1sdeq/veri/mintaka_veri_110.ipynb)

## Ne indirir

| Klasör | İçerik | Kaynak |
|---|---|---|
| `envanter/` | Dil başına eldeki veri miktarı (indirme yapmadan) | FineWeb-2, OPUS API |
| `flores/dev`, `flores/devtest` | Test seti | FLORES+ (Hugging Face'te koşul kabulü + `HF_TOKEN` gerekir) |
| `tek_dilli/<kod>.jsonl.gz` | Ön eğitim için düz metin, `{"text": ...}` | FineWeb-2, İngilizce için FineWeb sample-10BT |
| `paralel/eng_Latn-<kod>.tsv.gz` | `ingilizce<TAB>x<TAB>korpus` satırları | OPUS (NLLB, CCMatrix, TED2020, Tatoeba, OpenSubtitles…) |
| `ozet.csv` | Her dil için toplanan miktarlar | – |

Paralel çiftler GlotLID (fastText) ile dil doğrulamasından, uzunluk kurallarından ve tekrar elemesinden geçer.
Büyük OPUS zip'leri tamamen indirilmez; HTTP aralık istekleriyle yalnızca gereken baş kısım okunur.

## Varsayılan bütçe

- Tek dilli: toplam 10 GB metin, dil başına en fazla 0,6 GB. Pay, eldeki verinin 5. kökü oranında.
- Paralel: İngilizce-X çifti başına en fazla 500 bin cümle, tek korpustan en fazla 250 bin.

Hepsi notebook'un **AYARLAR** hücresinden değiştirilebilir. Bağlantı koparsa yeniden çalıştırmak yeterli: bitmiş dosyalar atlanır.

## Diller

İlk 56 dillik listeden verisi yeterli 44 dil, artı Avrupa'dan 29, Asya ve Orta Doğu'dan 21, Afrika'dan 15 ve Amerika'dan 1 dil.
Listeden çıkarılan 12 dil: Nijerya Pidgini, Batı Pencapça, Wu, Levanten Arapçası, Sudan Arapçası, Bhojpuri, Min Nan, Hakka, Jin, Avadhi, Xiang, Cezayir Arapçası.

## Bilinen boşluklar

- Lehçelerde ve yakın dil gruplarında (Kantonca, Mısır Arapçası, Maithili) dil doğrulaması kapalı, çünkü GlotLID bunları birbirine karıştırır.
- FLORES+ inmezse notebook nedenini büyük bir uyarıyla yazar: token yok, secret'a notebook erişimi kapalı, koşullar kabul edilmemiş ya da token geçersiz.

## Paralel veri v2: dengeli büyütme

v1'de her dil 500 bin çiftte kesildi ve tek bir korpustan en fazla 250 bin alındı. Bu ikinci sınır en çok küçük dillere zarar verdi: Tswana, Wolof, Lingala gibi dillerde verinin hemen hepsi NLLB'den geldiği için OPUS'ta milyonlarca çift dururken 220 bin çiftte kalındı. Büyük dillerde ise veri çoğunlukla TED ve Tatoeba'ydı, FLORES'in Wikipedia/haber diline az benziyordu.

v2 (`paralel_v2_hucre.py`, Kaggle notebook'larını `paralel_v2_hazirla.py` üretir):

| | v1 | v2 |
|---|---|---|
| Dil başına üst sınır | 500 bin (ham) | 1,15 M ham, temizlikten sonra ~1 M. **Her dile aynı sınır.** |
| Korpus başına sınır | 250 bin | yok; grup payı korpuslar arasında eşit bölünür |
| Kaynak sırası | sabit liste | önce Wikipedia/haber/sağlık (wikimedia, GlobalVoices, News-Commentary, WMT-News, ALT, tico-19, SMOL), sonra TED/QED, WikiMatrix (en fazla 300 bin), Tatoeba (100 bin), resmî belgeler (200 bin), altyazı (100 bin), dinî metin (20 bin), en son madenlenmiş web (NLLB, CCMatrix, ParaCrawl…) boşluğu doldurur |
| Ek kaynak | – | NLLB'nin AllenAI sürümü (OPUS'ta NLLB'si olmayan Sorani ve Kurmanci için), Google SMOL (insan çevirisi, CC BY 4.0) |
| Aynı cümlenin tekrarı | temizlikte yalnızca İngilizce tarafı ≤3 | toplarken iki taraf da ≤2 çift (spam ve Kuran çapraz çarpımı burada kesilir) |
| Arayüz metni | – | translatewiki çıkarıldı |

Çıktı v1 ile aynı biçimde: `mintaka_veri_temiz/paralel/eng_Latn-<kod>.tsv.gz`. Eğitime v1 ve v2 çıktıları birlikte eklenmemeli (aynı dil iki kez sayılır).

### Neden sınırsız değil

`ornekleme_simulasyon.py` eğitim scriptinin dil örnekleme kuralını (p ∝ n^(1/T), dil başına en fazla 5 tekrar) veriye uygular. `paralel_v2_tahmin.csv` dil başına tahmini miktarları içerir (OPUS envanteri ve v1 temizlik oranlarından; gerçek sayı notebook'lar bitince belli olur).

| Senaryo | Toplam çift | En çok / en az pay alan dil |
|---|---|---|
| v1 (şimdiki) | 39 M | 7,8 kat |
| v2, her dile 1 M sınır | ~100 M | 6,5 kat; 105 dil %0,7–0,95 arasında |
| Sınırsız | ~3,6 milyar | 839 kat; İspanyolca %2,8, Sorani %0,003 |

Sınırsız toplamak büyük dilleri boğar. Eşit sınırla 105 dilin payı neredeyse aynıdır; farkı yalnızca verisi gerçekten az olan 4 dil yaratır: Türkmence (~30 bin), Mısır Arapçası (~70 bin), Kantonca (~145 bin), Kurmanci (~150 bin). Sorani, NLLB AllenAI sayesinde 27 binden ~600 bine çıkar (tahmin).

Model boyutu veriyle değişmez (~87M parametre); daha çok veri, eğitimin aynı cümleleri tekrar görmek yerine yeni cümle görmesi demektir. Tokenlanmış veri eğitim makinesinin belleğinde ~12 GB tutar (uint16).

### Eğitimde dil dengesi önerisi

1. **Sıcaklık:** Eşit sınırla T=3 ile T=5 arasındaki fark küçük. T=5 ve `--ust_tekrar 5` önerilir; küçük dilleri 5 kattan fazla tekrarlamak ezberletir.
2. **Az verili 4 dil için veri, tekrar değil:** yakın dillerden aktarım kendiliğinden olur (Arapça→Mısır Arapçası, Mandarin→Kantonca, Türkçe/Azerice→Türkmence, Sorani→Kurmanci). Asıl çözüm, ilk model hazır olunca bu dillerin elimizdeki tek dilli metninden (FineWeb-2, dil başına 45–115 M karakter) geri çeviriyle sentetik çift üretmek.
3. **Sonuca göre yeniden ağırlık:** her oturumdan sonra dil başına FLORES dev puanına bakılır, hedefin altında kalan dillerin örnekleme ağırlığı sınırlı ölçüde artırılır (ör. en fazla 2 kat), hedefi geçenlerinki azaltılır. Böylece "biri %90, diğeri %30" farkı ölçülür ve bir sonraki oturumda kapatılır. Bu, eğitim scriptine `--dil_agirlik` seçeneği olarak eklenebilir.

### Çalıştırma

Kaggle'da CPU + internet, 5 notebook aynı anda (her biri ~22 dil). Önce tek notebook, 3 dil, dil başına 20 bin çiftle hızlı deneme:

```
python veri/paralel_v2_hazirla.py --deneme --gonder   # mintaka-paralel-v2-deneme
python veri/paralel_v2_hazirla.py --gonder            # mintaka-paralel-v2-1..5
```
