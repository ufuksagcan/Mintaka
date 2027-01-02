# Eğitimde dillerin örneklenme payını, eğitim scriptiyle (egitim/mintaka_egit.py, olasilik()) aynı kuralla hesaplar:
#   p ∝ n^(1/T), bir dil bir sanal dönemde en fazla ust_tekrar × n örnek alır, artan pay diğerlerine dağıtılır.
# Amaç: veri miktarı değişince "bir dil çok görürken diğeri az görür" durumunun oluşup oluşmadığını önceden görmek.
#
#   python veri/ornekleme_simulasyon.py                       # veri/paralel_v2_tahmin.csv, v1 ve v2 karşılaştırması
#   python veri/ornekleme_simulasyon.py --csv veri_ozet.csv --sutun uzunluk_sinirindan_sonra --T 3 --ust 5
import argparse, os
import numpy as np
import pandas as pd


def olasilik(sayi, sicaklik, ust_tekrar):
    sayi = np.asarray(sayi, np.float64)
    N, w = sayi.sum(), sayi ** (1.0 / sicaklik)
    sabit = np.zeros(len(sayi), bool)
    while True:
        p = np.where(sabit, ust_tekrar * sayi / N, 0.0)
        p[~sabit] = (1 - p.sum()) * w[~sabit] / w[~sabit].sum()
        yeni = ~sabit & (p * N > ust_tekrar * sayi * (1 + 1e-9))
        if not yeni.any():
            return p
        sabit |= yeni


def rapor(ad, kod, n, T, ust):
    p = olasilik(n, T, ust)
    tekrar = p * n.sum() / n
    o = np.argsort(p)
    print(f"\n{ad}  (T={T}, ust_tekrar={ust}, toplam {n.sum() / 1e6:.1f} M çift)")
    print(f"  pay: en büyük %{100 * p.max():.2f}, en küçük %{100 * p.min():.3f}, oran {p.max() / p.min():.1f}x; "
          f"medyan %{100 * np.median(p):.2f}")
    print("  en az pay alan 6 dil: " + ", ".join(f"{kod[i]} %{100 * p[i]:.2f} (x{tekrar[i]:.1f} tekrar)" for i in o[:6]))
    print("  en çok pay alan 3 dil: " + ", ".join(f"{kod[i]} %{100 * p[i]:.2f}" for i in o[-3:]))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "paralel_v2_tahmin.csv"))
    ap.add_argument("--sutun", nargs="*", default=["v1_egitime_giren", "v2_tahmini"])
    ap.add_argument("--T", type=float, nargs="*", default=[3.0, 5.0])
    ap.add_argument("--ust", type=float, default=5.0)
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    for s in a.sutun:
        for T in a.T:
            rapor(s, d.kod.values, d[s].values.astype(float), T, a.ust)


if __name__ == "__main__":
    main()
