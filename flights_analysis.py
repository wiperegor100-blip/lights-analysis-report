import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm, ttest_ind, mannwhitneyu
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
 
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 11
sns.set_style("whitegrid")
data_path = Path(__file__).with_name('flights_NY.csv')
df = pd.read_csv(data_path)
print(f"Строк до очистки: {len(df)}")
df = df.dropna()
print(f"Строк после очистки: {len(df)}")
# Добавляем скорость: distance (мили) / (air_time (мин) / 60) = mph
df['speed'] = df['distance'] / (df['air_time'] / 60)
print(f"Скорость: min={df['speed'].min():.1f}, max={df['speed'].max():.1f}, mean={df['speed'].mean():.1f} mph")
print("\n--- ЗАДАНИЕ 1 ---")
# Считаем уникальные самолёты у каждой компании
fleet_size = df.groupby('carrier')['tailnum'].nunique()
# Оставляем только компании с >200 самолётами
large_carriers = fleet_size[fleet_size > 200].index
df_large = df[df['carrier'].isin(large_carriers)].copy()
# Считаем вероятность задержки и сортируем по числу самолётов
delay_prob = df_large.groupby('carrier').agg(
    n_planes=('tailnum', 'nunique'),
    n_flights=('flight', 'count'),
    p_delay=('dep_delay', lambda x: (x > 0).mean())
).reset_index().sort_values('n_planes', ascending=False)
print(delay_prob)
print(f"Наибольшая вероятность задержки: {delay_prob.loc[delay_prob['p_delay'].idxmax(), 'carrier']}")
# График
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(
    delay_prob['carrier'],
    delay_prob['p_delay'],
    color=sns.color_palette("viridis", len(delay_prob)),
    edgecolor='white', linewidth=1.2, width=0.6
)
for bar, (_, row) in zip(bars, delay_prob.iterrows()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.005,
        f"{row['p_delay']:.3f}\n({row['n_planes']} бортов)",
        ha='center', va='bottom', fontsize=9, fontweight='bold'
    )
ax.set_title('Задание 1: Вероятность задержки вылета\n(авиакомпании с >200 самолётами, отсортированы по размеру парка)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Код авиакомпании', fontsize=12)
ax.set_ylabel('Вероятность задержки P(dep_delay > 0)', fontsize=12)
ax.set_ylim(0, max(delay_prob['p_delay']) + 0.08)
ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='P = 0.5')
ax.legend(fontsize=10)
plt.tight_layout()
plt.show()
print("\n--- ЗАДАНИЕ 2 ---")
plane_airtime = df.groupby('tailnum')['air_time'].mean()
mu = plane_airtime.mean()
sigma = plane_airtime.std()
print(f"μ = {mu:.2f} минут,  σ = {sigma:.2f} минут")
# 95% диапазон: μ ± 1.96σ
z_95 = norm.ppf(0.975)  # ≈ 1.96
lower_95 = mu - z_95 * sigma
upper_95 = mu + z_95 * sigma
print(f"95% диапазон: [{lower_95:.1f}, {upper_95:.1f}] минут")
# График
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(plane_airtime, bins=40, density=True, alpha=0.7,
        color='steelblue', edgecolor='white', label='Гистограмма (реальные данные)')
x_range = np.linspace(plane_airtime.min() - 20, plane_airtime.max() + 20, 300)
ax.plot(x_range, norm.pdf(x_range, mu, sigma), 'r-', linewidth=2.5,
        label=f'N(μ={mu:.1f}, σ={sigma:.1f})')
x_fill = np.linspace(lower_95, upper_95, 300)
ax.fill_between(x_fill, norm.pdf(x_fill, mu, sigma), alpha=0.2, color='orange',
                label=f'95% диапазон: [{lower_95:.1f}, {upper_95:.1f}] мин')
ax.axvline(lower_95, color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
ax.axvline(upper_95, color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
ax.axvline(mu, color='red', linestyle='-', linewidth=1.5, label=f'μ = {mu:.1f} мин')
ax.set_title('Задание 2: Среднее время в воздухе по самолётам', fontsize=13, fontweight='bold')
ax.set_xlabel('Среднее время в воздухе (минуты)', fontsize=12)
ax.set_ylabel('Плотность вероятности', fontsize=12)
ax.legend(fontsize=10)
plt.tight_layout()
plt.show()
print("\n--- ЗАДАНИЕ 3 ---")
# Средняя скорость каждого самолёта по компаниям WN и UA
speed_wn = df[df['carrier'] == 'WN'].groupby('tailnum')['speed'].mean()
speed_ua = df[df['carrier'] == 'UA'].groupby('tailnum')['speed'].mean()
print(f"WN: {len(speed_wn)} самолётов, μ={speed_wn.mean():.1f} mph")
print(f"UA: {len(speed_ua)} самолётов, μ={speed_ua.mean():.1f} mph")
t_stat, p_value = ttest_ind(speed_wn, speed_ua)
print(f"t-тест: t={t_stat:.4f}, p={p_value:.6f}")
print("Вывод: различие ЗНАЧИМО" if p_value < 0.05 else "Вывод: различие НЕ значимо")
# Вспомогательная функция — 95% доверительный интервал для среднего
def ci95(data):
    mean = np.mean(data)
    se = stats.sem(data)
    margin = stats.t.ppf(0.975, df=len(data)-1) * se
    return mean, mean - margin, mean + margin
mean_wn, ci_low_wn, ci_high_wn = ci95(speed_wn)
mean_ua, ci_low_ua, ci_high_ua = ci95(speed_ua)
print(f"95% ДИ WN: [{ci_low_wn:.2f}, {ci_high_wn:.2f}] mph")
print(f"95% ДИ UA: [{ci_low_ua:.2f}, {ci_high_ua:.2f}] mph")
 
# График
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, data, label, color, ci in zip(
    axes,
    [speed_wn, speed_ua],
    ['WN (Southwest Airlines)', 'UA (United Airlines)'],
    ['steelblue', 'coral'],
    [ci95(speed_wn), ci95(speed_ua)]
):
    ax.hist(data, bins=30, density=True, alpha=0.6, color=color, edgecolor='white', label='Данные')
    x_range = np.linspace(data.min() - 10, data.max() + 10, 300)
    ax.plot(x_range, stats.gaussian_kde(data)(x_range), color=color, linewidth=2.5, label='KDE')
    ax.axvline(ci[0], color='black', linestyle='-', linewidth=2, label=f'μ = {ci[0]:.1f} mph')
    ax.axvspan(ci[1], ci[2], alpha=0.3, color='yellow', label=f'95% ДИ: [{ci[1]:.1f}, {ci[2]:.1f}]')
    ax.axvline(ci[1], color='darkgoldenrod', linestyle='--', linewidth=1.5)
    ax.axvline(ci[2], color='darkgoldenrod', linestyle='--', linewidth=1.5)
    ax.set_title(f'{label}\n(n = {len(data)} самолётов)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Средняя скорость (mph)', fontsize=11)
    ax.set_ylabel('Плотность', fontsize=11)
    ax.legend(fontsize=9)
fig.suptitle(
    f'Задание 3: Скорости WN vs UA\nt={t_stat:.2f}, p={p_value:.4f} → Различие значимо ✓',
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
plt.show()
print("\n--- ЗАДАНИЕ 4 ---")
plane_stats = df.groupby('tailnum').agg(
    mean_speed=('speed', 'mean'),
    mean_distance=('distance', 'mean'),
    n_flights=('flight', 'count')
).reset_index()
plane_stats = plane_stats[plane_stats['n_flights'] >= 5]  # убираем ненадёжные оценки
 
X = plane_stats['mean_speed'].values.reshape(-1, 1)
y = plane_stats['mean_distance'].values
 
# Полиномиальная регрессия степени 2: y = a*x + b*x² + c
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
model = LinearRegression()
model.fit(X_poly, y)
r2 = model.score(X_poly, y)
print(f"R² = {r2:.4f} — модель объясняет {r2*100:.1f}% дисперсии")
 
x_line = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_pred_line = model.predict(poly.transform(x_line))
 
# График
fig, ax = plt.subplots(figsize=(12, 7))
sc = ax.scatter(plane_stats['mean_speed'], plane_stats['mean_distance'],
                c=plane_stats['n_flights'], cmap='Blues', alpha=0.5, s=20, label='Самолёты')
plt.colorbar(sc, ax=ax, label='Число рейсов')
ax.plot(x_line, y_pred_line, 'r-', linewidth=3,
        label=f'Полином. регрессия (степень 2), R²={r2:.3f}')
ax.set_title('Задание 4: Среднее расстояние vs средняя скорость', fontsize=13, fontweight='bold')
ax.set_xlabel('Средняя скорость (mph)', fontsize=12)
ax.set_ylabel('Среднее расстояние (мили)', fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()
plt.show()
print("\n--- ЗАДАНИЕ 5 ---")
features = plane_stats[['mean_speed', 'n_flights']].copy() 
# Масштабируем признаки — K-Means чувствителен к масштабу
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
inertias = []
k_range = range(2, 11)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    inertias.append(km.fit(X_scaled).inertia_)
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
plane_stats['cluster'] = kmeans.fit_predict(X_scaled)
 
cluster_stats = plane_stats.groupby('cluster').agg(
    count=('tailnum', 'count'),
    mean_speed=('mean_speed', 'mean'),
    mean_flights=('n_flights', 'mean'),
    mean_distance=('mean_distance', 'mean')
).round(1)
print(cluster_stats)
names = {}
names[cluster_stats['mean_speed'].idxmax()] = 'Быстрые (дальние маршруты)'
names[cluster_stats['mean_speed'].idxmin()] = 'Медленные (ближние маршруты)'
rest = [c for c in range(K) if c not in names]
if len(rest) >= 2:
    flights_vals = {c: cluster_stats.loc[c, 'mean_flights'] for c in rest}
    names[max(flights_vals, key=flights_vals.get)] = 'Активные (много рейсов)'
    names[min(flights_vals, key=flights_vals.get)] = 'Редкие рейсы'
print("\nИнтерпретация:")
for c, name in names.items():
    r = cluster_stats.loc[c]
    print(f"  Кластер {c} — {name}: {r['count']:.0f} самолётов, {r['mean_speed']:.0f} mph, {r['mean_flights']:.0f} рейсов")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
axes[0].plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].axvline(K, color='red', linestyle='--', linewidth=2, label=f'k = {K}')
axes[0].set_title('Метод локтя', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Число кластеров k', fontsize=12)
axes[0].set_ylabel('Инерция', fontsize=12)
axes[0].legend(fontsize=11)
colors = ['#e41a1c', '#377eb8', '#4daf4a', '#ff7f00']
for cid in range(K):
    mask = plane_stats['cluster'] == cid
    subset = plane_stats[mask]
    r = cluster_stats.loc[cid]
    label = f"Кластер {cid}: {names.get(cid, '')}\n(n={mask.sum()}, {r['mean_speed']:.0f} mph, {r['mean_flights']:.0f} рейсов)"
    axes[1].scatter(subset['mean_speed'], subset['n_flights'],
                    c=colors[cid], alpha=0.6, s=30, label=label)

centroids = scaler.inverse_transform(kmeans.cluster_centers_)
axes[1].scatter(centroids[:, 0], centroids[:, 1],
                c='black', marker='X', s=200, zorder=5, label='Центроиды')
axes[1].set_title(f'Задание 5: K-Means (k={K})', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Средняя скорость (mph)', fontsize=12)
axes[1].set_ylabel('Число рейсов', fontsize=12)
axes[1].legend(fontsize=9, loc='upper left')
plt.tight_layout()
plt.show()
