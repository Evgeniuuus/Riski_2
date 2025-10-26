import pandas as pd
import numpy as np


def normalize(freqs: np.ndarray) -> np.ndarray:
    total = freqs.sum()
    return freqs / total if total > 0 else np.zeros_like(freqs)


def compute_stats(freqs: np.ndarray, x: np.ndarray):
    p = normalize(freqs)
    mean = np.dot(p, x)
    variance = np.dot(p, (x - mean) ** 2)
    std = np.sqrt(variance)
    cv = std / mean * 100 if mean != 0 else np.nan
    return pd.Series({
        "Мат. Ожидание": mean,
        "Дисперсия": variance,
        "Корень (Дисперсия)": std,
        "коэффициент вариации (%)": cv,
        "Сумма частот": freqs.sum()
    })


x_vals = np.arange(0, 1000, 100)  # [0, 100, ..., 900]

data = {
    "a1": [15, 40, 60, 70, 80, 85, 90, 95, 97, 99],
    "a2": [0, 0, 30, 55, 70, 80, 85, 87, 89, 90],
    "a3": [0, 5, 9, 11, 18, 20, 22, 27, 29, 30],
    "a4": [0, 0, 0, 5, 12, 22, 45, 70, 90, 95],
}

df = pd.DataFrame(data, index=x_vals).T

stats_df = df.apply(lambda row: compute_stats(row.values, x_vals), axis=1)


pd.set_option("display.float_format", "{:.3f}".format)
stats_df.index.name = "Альтернатива"
print(stats_df)


sorted_stats = stats_df.sort_values("коэффициент вариации (%)")
summary = "\n".join(
    f"{idx}: M(x)={r['Мат. Ожидание']:.2f}, σ={r['Корень (Дисперсия)']:.2f}, "
    f"V={r['коэффициент вариации (%)']:.2f}% (частот всего {int(r['Сумма частот'])})"
    for idx, r in sorted_stats.iterrows()
)


resembling = sorted_stats.index[0]
resembling_row = sorted_stats.iloc[0]

print("\nСводка по альтернативам:")
for idx, r in sorted_stats.iterrows():
    print(f"{idx}: M = {r['Мат. Ожидание']:.1f}, σ = {r['Корень (Дисперсия)']:.1f}, V = {r['коэффициент вариации (%)']:.1f}%")
print(f"\nНаименее рискованная: {resembling} (V = {resembling_row['коэффициент вариации (%)']:.1f}%)")
