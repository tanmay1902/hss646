import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("clean_demandgrant.csv")

# -------------------------
# STYLE (NATURE-LIKE)
# -------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False
})

# -------------------------
# PREPROCESS
# -------------------------
df = df.dropna(subset=["year", "ministry", "total"])

# Compute share
df["share"] = df["total"] / df.groupby("year")["total"].transform("sum")

# -------------------------
# 1️⃣ MINISTRY BUDGET TREND
# -------------------------
top_min = df.groupby("ministry")["total"].mean().nlargest(6).index
filtered = df[df["ministry"].isin(top_min)]

pivot = filtered.pivot(index="year", columns="ministry", values="total")

plt.figure(figsize=(10,6))
pivot.plot(ax=plt.gca(), linewidth=2)

plt.axvline(2015, linestyle="--", color="red")

plt.title("Top Ministries Budget Allocation Over Time")
plt.ylabel("₹ Crore")

plt.legend(title="Ministry", fontsize=8)
plt.grid(alpha=0.2)
plt.savefig("figure1.png",dpi=300)
plt.show()

# -------------------------
# 2️⃣ MINISTRY SHARE
# -------------------------
pivot_share = filtered.pivot(index="year", columns="ministry", values="share")

plt.figure(figsize=(10,6))
pivot_share.plot(ax=plt.gca(), linewidth=2)

plt.axvline(2015, linestyle="--", color="red")

plt.title("Top Ministries Share of Total Expenditure")
plt.ylabel("Share")

plt.legend(title="Ministry", fontsize=8)
plt.grid(alpha=0.2)
plt.savefig("figure2.png",dpi=300)
plt.show()

# -------------------------
# 3️⃣ HHI OVER TIME
# -------------------------
def compute_hhi(df):
    hhi = []
    for year in sorted(df["year"].unique()):
        sub = df[df["year"] == year]
        shares = sub["total"] / sub["total"].sum()
        hhi.append((year, (shares**2).sum()))
    return pd.DataFrame(hhi, columns=["year","HHI"])

hhi_df = compute_hhi(df)

plt.figure(figsize=(8,5))
plt.scatter(hhi_df["year"], hhi_df["HHI"], linewidth=2)

plt.axvline(2015, linestyle="--", color="red")

plt.title("Expenditure Concentration (HHI)")
plt.ylabel("HHI")

plt.grid(alpha=0.2)
plt.savefig("figure3.png",dpi=300)
plt.show()

# -------------------------
# 4️⃣ HHI BOXPLOT (PRE vs POST)
# -------------------------
from scipy.stats import ttest_ind

# -------------------------
# HHI BOXPLOT + STATS
# -------------------------
pre_hhi = hhi_df[hhi_df["year"] < 2015]["HHI"]
post_hhi = hhi_df[hhi_df["year"] >= 2015]["HHI"]

# Welch t-test
tstat, pval = ttest_ind(post_hhi, pre_hhi, equal_var=False)

# Effect size (Cohen's d)
def cohens_d(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)

d = cohens_d(post_hhi, pre_hhi)

plt.figure(figsize=(6,5))

box = plt.boxplot(
    [pre_hhi, post_hhi],
    labels=["Pre-2015", "Post-2015"],
    patch_artist=True
)

# Colors
box['boxes'][0].set_facecolor("#a6cee3")
box['boxes'][1].set_facecolor("#1f78b4")

# Mean lines
means = [pre_hhi.mean(), post_hhi.mean()]
for i, mean in enumerate(means):
    plt.plot([i+1-0.2, i+1+0.2], [mean, mean], color='black', linewidth=2)


plt.title("HHI Distribution: Pre vs Post 2015")
plt.ylabel("HHI")

plt.grid(alpha=0.2)
plt.savefig("figure4.png",dpi=300)
plt.show()

print("\n📊 HHI Statistical Test")
print("p-value:", pval)
print("Effect size (Cohen's d):", d)
# -------------------------
# HHI with trend line
# -------------------------

# -------------------------
# HHI TREND WITH MEANS
# -------------------------
plt.figure(figsize=(8,5))

plt.plot(hhi_df["year"], hhi_df["HHI"], marker='o')

# Mean lines
plt.hlines(pre_hhi.mean(), xmin=min(hhi_df["year"]), xmax=2014,
           linestyles="dashed", label="Pre Mean")

plt.hlines(post_hhi.mean(), xmin=2015, xmax=max(hhi_df["year"]),
           linestyles="dashed", label="Post Mean")

plt.axvline(2015, linestyle="--", color="red")

plt.title("HHI Trend with Structural Break")
plt.ylabel("HHI")

plt.legend()
plt.grid(alpha=0.2)
plt.savefig("figure5.png",dpi=300)
plt.show()

# -------------------------
# MINISTRY COMPOSITION (STACKED)
# -------------------------

# Take top 8 ministries (clean visualization)
top_min = df.groupby("ministry")["total"].mean().nlargest(8).index

filtered = df[df["ministry"].isin(top_min)]

pivot_min = filtered.pivot(index="year", columns="ministry", values="total")

# Convert to share
pivot_min = pivot_min.div(pivot_min.sum(axis=1), axis=0)

plt.figure(figsize=(10,6))
pivot_min.plot.area(ax=plt.gca(), alpha=0.85)

plt.axvline(2015, linestyle="--", color="red")

plt.title("Ministry-wise Expenditure Composition")
plt.ylabel("Share of Total Budget")

plt.legend(title="Ministry", fontsize=8)
plt.savefig("figure6.png",dpi=300)
plt.show()
# -------------------------
# 6️⃣ GROWTH RATE (MACRO VIEW)
# -------------------------
df["growth"] = df.groupby("ministry")["total"].pct_change()*100

growth = df.groupby("year")["growth"].mean()

plt.figure(figsize=(8,5))
plt.plot(growth.index, growth.values, linewidth=2)

plt.axhline(0, linestyle="--")
plt.axvline(2015, linestyle="--", color="red")

plt.title("Average Growth Rate of Spending (%)")
plt.savefig("figure7.png",dpi=300)
plt.show()

# -------------------------
# 7️⃣ VOLATILITY (IMPORTANT INSIGHT)
# -------------------------
vol = df.groupby("ministry")["total"].std().sort_values(ascending=False)

plt.figure(figsize=(10,6))
vol.head(10).plot(kind="bar")

plt.title("Top Ministries by Spending Volatility")
plt.savefig("figure8.png",dpi=300)
plt.show()

# -------------------------
# 8️⃣ RANK DYNAMICS (STRUCTURAL CHANGE)
# -------------------------
df["rank"] = df.groupby("year")["total"].rank(ascending=False)

pivot_rank = df.pivot(index="year", columns="ministry", values="rank")

plt.figure(figsize=(10,6))
pivot_rank[top_min].plot(ax=plt.gca())

plt.gca().invert_yaxis()
plt.axvline(2015, linestyle="--", color="red")

plt.title("Ministry Rank Dynamics (1 = highest)")
plt.savefig("figure9.png",dpi=300)
plt.show()