import pandas as pd
import numpy as np
import scipy.stats as stats

# =================================================================
# 1. ЗАГРУЗКА ДАННЫХ
# =================================================================

try:
    df = pd.read_csv('RGR2_A-4_X1-X4.csv', sep=';')
    x1 = df['X1']
    x2 = df['X2']
    x3 = df['X3']
    x4 = df['X4']
except FileNotFoundError:
    print("Ошибка: Файл не найден.")
    exit()

n = len(df)
alpha = 0.05

print(f"--- Результаты РГР (Вариант А-4, n={n}) ---\n")

# =================================================================
# ПУНКТ 4.2: СРАВНЕНИЕ СРЕДНИХ (t-критерий)
# =================================================================
# проверим равенство дисперсий (тест Левена), чтобы выбрать вид t-теста
stat_lev, p_lev = stats.levene(x1, x2)
equal_vars = p_lev > alpha

t_stat, p_val_t = stats.ttest_ind(x1, x2, equal_var=equal_vars)

print(f"4.2. Сравнение средних (t-test):")
print(f"   t-статистика: {t_stat:.4f}")
print(f"   p-value: {p_val_t:.4f}")
print(f"   Результат: {'H0 принимается' if p_val_t > alpha else 'H0 отвергается'}\n")

# =================================================================
# ПУНКТ 4.3: ГИПОТЕЗА О ДИСПЕРСИИ X3 (sigma^2 = 56.28)
# =================================================================
sigma0_sq = 56.28
s_sq_3 = x3.var(ddof=1)
chi2_val = (n - 1) * s_sq_3 / sigma0_sq

# Двусторонний критерий
p_val_chi = 2 * min(stats.chi2.cdf(chi2_val, n - 1), 1 - stats.chi2.cdf(chi2_val, n - 1))

print(f"4.3. Гипотеза о дисперсии X3 (H0: sigma^2 = {sigma0_sq}):")
print(f"   Исправленная дисперсия S^2: {s_sq_3:.4f}")
print(f"   chi2-статистика: {chi2_val:.4f}")
print(f"   p-value: {p_val_chi:.4f}")
print(f"   Результат: {'H0 принимается' if p_val_chi > alpha else 'H0 отвергается'}\n")

# =================================================================
# ПУНКТ 4.4: НЕПАРАМЕТРИЧЕСКИЙ КРИТЕРИЙ (Манн-Уитни)
# =================================================================
u_stat, p_val_mw = stats.mannwhitneyu(x1, x2, alternative='two-sided')

print(f"4.4. Критерий Манна-Уитни (X1 vs X2):")
print(f"   U-статистика: {u_stat:.4f}")
print(f"   p-value: {p_val_mw:.4f}\n")

# =================================================================
# ПУНКТ 4.5: КРИТЕРИЙ ПИРССОНА ДЛЯ X4 (Exp, lambda = 0.104)
# =================================================================
lambd = 0.104

# Определяем интервалы
bins = [0, 2, 5, 8, 12, 17, 25, np.inf]
obs_freq, _ = np.histogram(x4, bins=bins)

# Расчет теоретических частот
probs = []
for i in range(len(bins)-1):
    # F(right) - F(left) для экспоненциального распределения
    p = stats.expon.cdf(bins[i+1], scale=1/lambd) - stats.expon.cdf(bins[i], scale=1/lambd)
    probs.append(p)

exp_freq = np.array(probs) * n

# Критерий хи-квадрат Пирсона
chi2_pearson, p_val_pearson = stats.chisquare(f_obs=obs_freq, f_exp=exp_freq)

print(f"4.5. Критерий Пирсона для X4 (Exp, lambda={lambd}):")
print(f"   chi2-статистика: {chi2_pearson:.4f}")
print(f"   p-value: {p_val_pearson:.4f}")
print(f"   Результат: {'H0 принимается' if p_val_pearson > alpha else 'H0 отвергается'}\n")

