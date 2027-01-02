# Tokenizer

`mintaka_tokenizer.py`, temizlenmiş veriden (Kaggle'daki `mintaka-veri-temizlik-1..5` notebook'larının Output'u) dillere dengeli bir örneklem çeker ve aynı örneklemle üç SentencePiece modeli eğitir: 32K (Mintaka-S), 64K (Mintaka-M), 128K (Mintaka-L).

## Nasıl çalışır

1. **Ölçüm:** her dilde eldeki karakter sayılır (tek dilli metin + paralel verinin o dildeki tarafı; İngilizce için tek dilli + tüm paralel dosyaların İngilizce tarafı).
2. **Dengeli bütçe:** dil başına pay `n ** 0.1` ile orantılıdır (`--alfa`; ilk sürüm 0.3 idi). Böylece Rusça gibi büyük diller kısılır, Tigrice ya da Luganda gibi küçükler öne çekilir. Toplam ~800 milyon karakter (`--toplam`); bir dil elinde olandan fazla istenirse artan pay diğerlerine dağıtılır.
3. **Örneklem:** her dosyadan rastgele satırlar seçilir; seçilenlerin ~%1'i (dil başına en fazla 2.000 satır) ölçüm için ayrılır ve eğitime girmez.
4. **SentencePiece unigram:** `byte_fallback` açık (bilinmeyen karakter hiç oluşmaz, nadir karakter baytlara düşer), `character_coverage=0.99995` (Çincede bayta düşen token %5,9'dan %0,6'ya iner), rakamlar tek tek bölünür, `koru` normalleştirmesi (aşağıda). Eğitime en fazla 4 milyon satır girer.
5. **Rapor:** ayrılmış satırlarda her dil için token/100 karakter, token/kelime, bayta düşme ve geri çevirme oranları.

## Normalleştirme: `koru` (v2)

İlk sürüm `nmt_nfkc` kullanıyordu ve bazı karakterleri geri dönüşsüz değiştiriyordu: Farsça ZWNJ ve Khmerce ZWSP boşluk oluyordu, tam genişlikli CJK noktalama ASCII'ye dönüyordu, Bengalce/Pencapça/Oriya nuktalı harfler, Tay/Lao sara am ve Ermenice և ayrıştırılıyordu. Bu yüzden FLORES devtest'te kusursuz bir çeviri bile 16 dilde 99,5 chrF++'nın altında kalıyordu (Kantonca 78, Çince 78, Khmerce 78, Laoca 92, Farsça 93).

`koru` yalnızca boşluk türlerini tek boşluğa çevirir, kontrol karakterlerini ve BOM'u siler, gerisine dokunmaz (kural dosyası `mintaka_koru.tsv`, modelin içine gömülüdür). Sonuç: 110 dilin hepsinde tavan ≥ 99,98. `--normal nmt_nfkc` eski davranışı verir.

`--flores <klasör>` verilirse `flores_tavan.csv` yazılır: her dil için tavan chrF++ ve parite (dilin FLORES token sayısı / İngilizcenin). Parite diller arası adaletin ölçüsüdür.

## Özel tokenlar

| id | token |
|---|---|
| 0 | `<pad>` |
| 1 | `<unk>` |
| 2 | `<s>` |
| 3 | `</s>` |
| 4… | dil etiketleri `<tur_Latn>` gibi: eğitimdeki 110 dil + FLORES-200'ün 202 kodunun birleşimi (alfabetik), sonra `<mask>`, `<sep>`, `<bt>`, `<yapay>` ve 16 boş yer |

FLORES-200 etiketleri şimdiden sözlükte olduğu için ~200 dile çıkarken tokenizer'ı yeniden eğitmek gerekmez. Etiketler kontrol simgesidir: metinde `<tur_Latn>` yazsa bile o tokena dönüşmez, yalnızca id olarak eklenir (`sp.piece_to_id("<tur_Latn>")`).

## Çalıştırma

Kaggle API anahtarı ortamdayken:

```
python tokenizer/kaggle_gonder.py --gonder
```

Script, `mintaka-tokenizer` adlı özel bir Kaggle CPU notebook'u olarak çalışır; girdi olarak 5 temizlik notebook'unun Output'unu bağlar. Çıktı, notebook'un Output sekmesinde `mintaka_tokenizer/`:

- `mintaka_32k.model`, `mintaka_64k.model`, `mintaka_128k.model` (+ `.vocab`)
- `dil_etiketleri.json`: etiket listesi ve eğitim dilleri
- `orneklem_ozet.csv`: dil başına eldeki ve örneklenen karakter
- `tokenizer_rapor.csv`: dil başına ölçümler

Yerelde küçük deneme: `python tokenizer/mintaka_tokenizer.py --giris <mintaka_veri_temiz'i içeren klasör> --cikis /tmp/tok --sozluk 8000 --toplam 3e7`

Kullanım:

```python
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file="mintaka_64k.model")
ids = [sp.piece_to_id("<tur_Latn>")] + sp.encode("Merhaba dünya") + [sp.eos_id()]
```
