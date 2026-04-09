"""
============================================================
  E-Commerce Customer Behavior: Statistical Analysis
  Portfolio Project | Author: Akmal Toshqo'ziyev
  GitHub: github.com/thed700
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Aesthetic Config ──────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor':  '#0D1117',
    'axes.facecolor':    '#161B22',
    'axes.edgecolor':    '#30363D',
    'axes.labelcolor':   '#C9D1D9',
    'axes.titlecolor':   '#F0F6FC',
    'xtick.color':       '#8B949E',
    'ytick.color':       '#8B949E',
    'text.color':        '#C9D1D9',
    'grid.color':        '#21262D',
    'grid.linewidth':    0.6,
    'font.family':       'monospace',
    'axes.titlesize':    13,
    'axes.labelsize':    10,
    'xtick.labelsize':   8,
    'ytick.labelsize':   8,
})

ACCENT   = '#58A6FF'   # blue
GREEN    = '#3FB950'   # green
ORANGE   = '#F78166'   # red-orange
PURPLE   = '#BC8CFF'   # purple
YELLOW   = '#E3B341'   # yellow
BG_DARK  = '#0D1117'
BG_MID   = '#161B22'

np.random.seed(42)

# ════════════════════════════════════════════════════════════
# 1. SYNTHETIC DATA GENERATION
# ════════════════════════════════════════════════════════════
print("\n📦 Generating synthetic dataset...")

N = 1200  # number of transactions

customer_ids = [f"CUST_{str(i).zfill(5)}" for i in range(1, N + 1)]

# Purchase amounts: mostly normal, with a right tail (realistic e-commerce)
purchase_amount = np.concatenate([
    np.random.normal(loc=85, scale=30, size=int(N * 0.85)),
    np.random.exponential(scale=200, size=int(N * 0.15))
])
np.random.shuffle(purchase_amount)
purchase_amount = np.abs(purchase_amount[:N])

# Conversion: 5% success rate (binary)
conversion_success = np.random.binomial(n=1, p=0.05, size=N)

# Arrival time: Poisson-distributed orders per hour (lambda=12)
arrival_time = np.random.poisson(lam=12, size=N)

df = pd.DataFrame({
    'Customer_ID':        customer_ids,
    'Purchase_Amount':    purchase_amount.round(2),
    'Conversion_Success': conversion_success,
    'Arrival_Time':       arrival_time,
})

print(f"✅ Dataset created: {len(df):,} records")
print(df.describe().round(2))


# ════════════════════════════════════════════════════════════
# 2. STATISTICAL ANALYSIS
# ════════════════════════════════════════════════════════════

# ── 2.1 Normal Distribution & Z-Score ────────────────────
mu    = df['Purchase_Amount'].mean()
sigma = df['Purchase_Amount'].std()
df['Z_Score'] = (df['Purchase_Amount'] - mu) / sigma
outliers = df[np.abs(df['Z_Score']) > 3]

print(f"\n📊 Normal Distribution Analysis")
print(f"   Mean: ${mu:.2f}  |  Std: ${sigma:.2f}")
print(f"   Outliers (|Z|>3): {len(outliers)} customers")
print(f"   💡 Business Insight: Customers with |Z|>3 are flagged for VIP "
      f"upselling or fraud review, protecting revenue at the extremes.")

# ── 2.2 Binomial Distribution ────────────────────────────
p_conv = 0.05
n_sessions = 200
k_vals = np.arange(0, 26)
binom_pmf = stats.binom.pmf(k_vals, n=n_sessions, p=p_conv)

k_exact = 8
prob_exact = stats.binom.pmf(k_exact, n=n_sessions, p=p_conv)

print(f"\n🎯 Binomial Distribution Analysis")
print(f"   P(X={k_exact} | n={n_sessions}, p={p_conv}) = {prob_exact:.4f}")
print(f"   💡 Business Insight: Knowing the conversion probability helps "
      f"marketing teams set realistic KPIs and budget ad spend efficiently.")

# ── 2.3 Poisson Distribution ─────────────────────────────
lambda_orders = 12  # average orders per hour
k_range = np.arange(0, 31)
poisson_pmf = stats.poisson.pmf(k_range, mu=lambda_orders)

peak_threshold = 20
prob_peak = 1 - stats.poisson.cdf(peak_threshold, mu=lambda_orders)

print(f"\n⚡ Poisson Distribution Analysis")
print(f"   λ = {lambda_orders} orders/hour")
print(f"   P(X > {peak_threshold}) = {prob_peak:.4f}  ← peak surge probability")
print(f"   💡 Business Insight: Poisson modeling lets logistics teams "
      f"pre-allocate warehouse staff before high-traffic hours hit.")

# ── 2.4 Central Limit Theorem ────────────────────────────
source_dist = np.random.exponential(scale=50, size=50_000)
sample_sizes = [5, 30, 100, 500]
sample_means = {}
for n in sample_sizes:
    means = [np.mean(np.random.choice(source_dist, size=n, replace=False))
             for _ in range(2000)]
    sample_means[n] = means

print(f"\n📐 Central Limit Theorem Simulation")
for n, means in sample_means.items():
    print(f"   n={n:>4}: mean={np.mean(means):.2f}  std={np.std(means):.3f}")
print(f"   💡 Business Insight: CLT validates using sample surveys to "
      f"estimate population-wide customer spending with confidence intervals.")


# ════════════════════════════════════════════════════════════
# 3. DASHBOARD VISUALIZATION
# ════════════════════════════════════════════════════════════
print("\n🎨 Rendering dashboard...")

fig = plt.figure(figsize=(18, 14), facecolor=BG_DARK)
fig.suptitle(
    "E-Commerce Statistical Analysis Dashboard",
    fontsize=20, fontweight='bold', color='#F0F6FC',
    y=0.97, fontfamily='monospace'
)
fig.text(0.5, 0.945, "1,200 Customer Transactions · scipy · numpy · pandas",
         ha='center', fontsize=9, color='#8B949E', fontfamily='monospace')

gs = gridspec.GridSpec(2, 2, figure=fig,
                       left=0.06, right=0.97,
                       top=0.92, bottom=0.07,
                       hspace=0.38, wspace=0.28)

# ── Plot 1: Normal Distribution ───────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
x_norm = np.linspace(df['Purchase_Amount'].min(), df['Purchase_Amount'].max(), 300)
pdf_vals = stats.norm.pdf(x_norm, mu, sigma)

ax1.hist(df['Purchase_Amount'], bins=55, density=True,
         color=ACCENT, alpha=0.25, edgecolor='none', label='Observed Data')
ax1.plot(x_norm, pdf_vals, color=ACCENT, lw=2.5, label=f'N(μ={mu:.0f}, σ={sigma:.0f})')

# shade outlier zones
left_x = x_norm[x_norm < mu - 3*sigma]
right_x = x_norm[x_norm > mu + 3*sigma]
if len(left_x):
    ax1.fill_between(left_x, stats.norm.pdf(left_x, mu, sigma),
                     color=ORANGE, alpha=0.45, label='Outliers |Z|>3')
if len(right_x):
    ax1.fill_between(right_x, stats.norm.pdf(right_x, mu, sigma),
                     color=ORANGE, alpha=0.45)

ax1.axvline(mu, color=GREEN, lw=1.5, ls='--', alpha=0.8, label=f'μ=${mu:.0f}')
ax1.set_title('① Normal Distribution — Purchase Amount', pad=10)
ax1.set_xlabel('Purchase Amount ($)')
ax1.set_ylabel('Probability Density')
ax1.legend(fontsize=7.5, framealpha=0.2, loc='upper right')
ax1.grid(True, alpha=0.3)

# annotation
ax1.annotate(f'{len(outliers)} outliers\nflagged',
             xy=(df['Purchase_Amount'].quantile(0.998), 0.003),
             fontsize=7.5, color=ORANGE,
             ha='right',
             bbox=dict(boxstyle='round,pad=0.3', fc='#1C2128', ec=ORANGE, alpha=0.7))

# ── Plot 2: Binomial Distribution ────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
bar_colors = [ORANGE if k == k_exact else PURPLE for k in k_vals]
bars = ax2.bar(k_vals, binom_pmf, color=bar_colors, alpha=0.85,
               edgecolor='none', width=0.75)

# highlight exact bar
ax2.bar(k_exact, binom_pmf[k_exact], color=ORANGE, alpha=1.0,
        edgecolor=YELLOW, linewidth=1.5, width=0.75,
        label=f'P(X={k_exact}) = {prob_exact:.4f}')

ax2.axvline(n_sessions * p_conv, color=GREEN, lw=2, ls='--',
            label=f'E[X] = {n_sessions*p_conv:.0f}')
ax2.set_title(f'② Binomial Distribution — Conversions (n={n_sessions}, p={p_conv})', pad=10)
ax2.set_xlabel('Number of Conversions (k)')
ax2.set_ylabel('Probability P(X=k)')
ax2.legend(fontsize=7.5, framealpha=0.2)
ax2.grid(True, alpha=0.3)

# ── Plot 3: Poisson Distribution ─────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
poisson_colors = [ORANGE if k > peak_threshold else ACCENT for k in k_range]
ax3.bar(k_range, poisson_pmf, color=poisson_colors, alpha=0.85,
        edgecolor='none', width=0.75)

ax3.axvline(lambda_orders, color=GREEN, lw=2, ls='--',
            label=f'λ = {lambda_orders} orders/hr')
ax3.axvline(peak_threshold, color=ORANGE, lw=1.5, ls=':',
            label=f'Peak threshold (>{peak_threshold})')

ax3.set_title(f'③ Poisson Distribution — Orders per Hour (λ={lambda_orders})', pad=10)
ax3.set_xlabel('Orders per Hour')
ax3.set_ylabel('Probability P(X=k)')
ax3.legend(fontsize=7.5, framealpha=0.2)
ax3.grid(True, alpha=0.3)

ax3.annotate(f'P(surge) = {prob_peak:.3f}',
             xy=(peak_threshold + 1, poisson_pmf[peak_threshold] * 0.6),
             fontsize=8, color=ORANGE,
             bbox=dict(boxstyle='round,pad=0.3', fc='#1C2128', ec=ORANGE, alpha=0.8))

# ── Plot 4: Central Limit Theorem ────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
clt_colors = [PURPLE, ACCENT, GREEN, YELLOW]
pop_mean = np.mean(source_dist)

for i, (n, means) in enumerate(sample_means.items()):
    ax4.hist(means, bins=45, density=True, alpha=0.45,
             color=clt_colors[i], edgecolor='none', label=f'n={n}')

ax4.axvline(pop_mean, color='white', lw=2, ls='--', alpha=0.9,
            label=f'Population μ = {pop_mean:.1f}')
ax4.set_title('④ Central Limit Theorem — Sample Mean Distributions', pad=10)
ax4.set_xlabel('Sample Mean ($)')
ax4.set_ylabel('Density')
ax4.legend(fontsize=7.5, framealpha=0.2, ncol=2)
ax4.grid(True, alpha=0.3)

ax4.annotate('Exponential source → Gaussian means',
             xy=(0.5, 0.04), xycoords='axes fraction',
             fontsize=7.5, color='#8B949E', ha='center',
             style='italic')

# ── Footer ────────────────────────────────────────────────
fig.text(0.06, 0.01,
         "① Outliers (|Z|>3): VIP/Fraud candidates  "
         "② Binom: Set realistic conversion KPIs  "
         "③ Poisson: Staff surge hours proactively  "
         "④ CLT: Validate sample-based estimates",
         fontsize=7.5, color='#6E7681', fontfamily='monospace')

plt.savefig('/mnt/user-data/outputs/ecommerce_stats_dashboard.png',
            dpi=150, bbox_inches='tight', facecolor=BG_DARK)
print("✅ Dashboard saved → ecommerce_stats_dashboard.png")
plt.close()

# ════════════════════════════════════════════════════════════
# 4. SUMMARY REPORT
# ════════════════════════════════════════════════════════════
print("\n" + "═"*55)
print("  STATISTICAL ANALYSIS — BUSINESS SUMMARY")
print("═"*55)
print(f"  Dataset      : {N:,} customer transactions")
print(f"  ① Normal     : μ=${mu:.2f}, σ=${sigma:.2f}")
print(f"                 {len(outliers)} outlier(s) detected (|Z|>3)")
print(f"  ② Binomial   : P(X={k_exact}|n={n_sessions},p={p_conv}) = {prob_exact:.4f}")
print(f"                 Expected conversions = {n_sessions*p_conv:.0f}")
print(f"  ③ Poisson    : λ={lambda_orders}/hr, P(surge>{peak_threshold}) = {prob_peak:.4f}")
print(f"  ④ CLT        : Exponential → Normal (as n→∞)")
print("═"*55)
print("  GitHub: github.com/thed700")
print("═"*55 + "\n")
