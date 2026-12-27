# Veri

`mintaka_veri_56.ipynb`, Mintaka'nın ilk sürümündeki 56 dilin verisini indirir. Kaggle'da ve Colab'da çalışır, iş çekirdek sayısı kadar paralel yürür.

- **Kaggle (önerilen):** notebook'u File > Import Notebook ile yükle, Internet: On, Accelerator: TPU VM v3-8 (96 çekirdek), Secrets'a `HF_TOKEN` ekle, Save Version > Save & Run All. Arka planda çalışır, çıktılar Output sekmesine düşer.
- **Colab:** [Colab'da aç](https://colab.research.google.com/github/ufuksagcan/Mintaka/blob/claude/project-thread-c1sdeq/veri/mintaka_veri_56.ipynb)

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

## Bilinen boşluklar

- FineWeb-2'de olmayan diller: Sudan Arapçası (apd), Jin Çincesi (cjy), Xiang Çincesi (hsn).
- FLORES+'ta test seti olmayan diller: Nijerya Pidgini, Batı Pencapça, Wu, Min Nan, Hakka, Jin, Xiang, Cezayir Arapçası.
- Lehçeler ve Çince türlerinde dil doğrulaması kapalı, çünkü GlotLID bunları birbirine karıştırır.
