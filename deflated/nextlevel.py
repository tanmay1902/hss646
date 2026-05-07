import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os
# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("clean_demandgrant.csv")
print("hululluull")
# -------------------------
# COMPUTE HHI
# -------------------------
def compute_hhi(df):
    hhi = []
    for year in sorted(df["year"].unique()):
        sub = df[df["year"] == year]
        shares = sub["total"] / sub["total"].sum()
        hhi.append((year, (shares**2).sum()))
    return pd.DataFrame(hhi, columns=["year","HHI"])

hhi_df = compute_hhi(df)

# -------------------------
# CREATE ITS VARIABLES
# -------------------------
hhi_df["time"] = np.arange(len(hhi_df))

# Intervention (2015)
hhi_df["post"] = (hhi_df["year"] >= 2015).astype(int)

# Time after intervention
hhi_df["time_post"] = hhi_df["time"] * hhi_df["post"]

# -------------------------
# REGRESSION
# -------------------------
X = hhi_df[["time", "post", "time_post"]]
X = sm.add_constant(X)

y = hhi_df["HHI"]

model = sm.OLS(y, X).fit()

print(model.summary())

plt.figure(figsize=(5,5))

plt.plot(hhi_df["year"], y, label="Observed", marker='o')
plt.plot(hhi_df["year"], model.predict(X), label="ITS Fit")

plt.axvline(2015, linestyle="--", color="red")

plt.legend()
plt.title("Interrupted Time Series: HHI")
plt.savefig("its.png",dpi=300)
plt.show()

from scipy import stats

# Split data
pre = hhi_df[hhi_df["year"] < 2015]
post = hhi_df[hhi_df["year"] >= 2015]

# Fit models
def fit_model(data):
    X = sm.add_constant(data["time"])
    return sm.OLS(data["HHI"], X).fit()

model_full = fit_model(hhi_df)
model_pre = fit_model(pre)
model_post = fit_model(post)

# RSS
rss_full = sum(model_full.resid**2)
rss_pre = sum(model_pre.resid**2)
rss_post = sum(model_post.resid**2)

# Parameters
k = 2  # intercept + slope
n = len(hhi_df)

# Chow statistic
F = ((rss_full - (rss_pre + rss_post)) / k) / ((rss_pre + rss_post) / (n - 2*k))

p_value = 1 - stats.f.cdf(F, k, n - 2*k)

print("\n📊 Chow Test")
print("F-stat:", F)
print("p-value:", p_value)

import statsmodels.formula.api as smf

# -------------------------
# PREP DATA
# -------------------------
df = pd.read_csv("clean_demandgrant.csv")

df = df.dropna(subset=["year","ministry","total"])

# Share
df["share"] = df["total"] / df.groupby("year")["total"].transform("sum")

# Post dummy
df["post"] = (df["year"] >= 2015).astype(int)

# -------------------------
# PANEL REGRESSION
# -------------------------
model = smf.ols(
    "share ~ post + C(ministry) + C(year)",
    data=df
).fit()

print(model.summary())

def gini(array):
    array = np.sort(array)
    n = len(array)
    return (2 * np.sum((np.arange(1, n+1) * array)) / (n * np.sum(array))) - (n + 1) / n

gini_list = []

for year in sorted(df["year"].unique()):
    sub = df[df["year"] == year]
    values = sub["total"].values
    gini_list.append((year, gini(values)))

gini_df = pd.DataFrame(gini_list, columns=["year", "gini"])

# Plot
plt.figure(figsize=(5,5))
plt.plot(gini_df["year"], gini_df["gini"], marker='o')

plt.axvline(2015, linestyle="--", color="red")

plt.title("Inequality of Budget Allocation (Gini Index)")
plt.ylabel("Gini")
plt.savefig("gini.png",dpi=300)
plt.show()


def entropy(shares):
    return -np.sum(shares * np.log(shares + 1e-10))

entropy_list = []

for year in sorted(df["year"].unique()):
    sub = df[df["year"] == year]
    shares = sub["total"] / sub["total"].sum()
    entropy_list.append((year, entropy(shares)))

entropy_df = pd.DataFrame(entropy_list, columns=["year", "entropy"])

plt.figure(figsize=(5,5))
plt.plot(entropy_df["year"], entropy_df["entropy"], marker='o')

plt.axvline(2015, linestyle="--", color="red")

plt.title("Budget Diversification (Entropy)")
plt.ylabel("Entropy")
plt.savefig("entropy.png",dpi=300)
plt.show()

topk_list = []

for year in sorted(df["year"].unique()):
    sub = df[df["year"] == year]
    shares = sub["total"] / sub["total"].sum()
    
    top3 = shares.sort_values(ascending=False).head(3).sum()
    top5 = shares.sort_values(ascending=False).head(5).sum()
    
    topk_list.append((year, top3, top5))

topk_df = pd.DataFrame(topk_list, columns=["year", "top3", "top5"])

plt.figure(figsize=(5,5))
plt.plot(topk_df["year"], topk_df["top3"], label="Top 3")
plt.plot(topk_df["year"], topk_df["top5"], label="Top 5")

plt.axvline(2015, linestyle="--", color="red")

plt.title("Dominance of Top Ministries")
plt.ylabel("Share")

plt.legend()
plt.savefig("topk.png",dpi=300)
plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("clean_demandgrant.csv")

# -------------------------
# CLEAN
# -------------------------
df = df.dropna(subset=["year", "ministry", "capital"])

# -------------------------
# FUNCTIONS
# -------------------------
def gini(array):
    array = np.sort(array)
    n = len(array)
    return (2 * np.sum((np.arange(1, n+1) * array)) / (n * np.sum(array))) - (n + 1) / n

def entropy(shares):
    return -np.sum(shares * np.log(shares + 1e-10))

# -------------------------
# COMPUTE METRICS
# -------------------------
results = []

for year in sorted(df["year"].unique()):
    
    sub = df[df["year"] == year]
    
    values = sub["capital"].values
    
    # Remove zeros (optional but safer for entropy)
    values = values[values > 0]
    
    if len(values) > 1:
        g = gini(values)
        
        shares = values / values.sum()
        e = entropy(shares)
        
        results.append((year, g, e))

res_df = pd.DataFrame(results, columns=["year", "gini_capital", "entropy_capital"])

# -------------------------
# STYLE
# -------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False
})

# -------------------------
# PLOT 1: GINI (CAPITAL)
# -------------------------
plt.figure(figsize=(5,5))
plt.plot(res_df["year"], res_df["gini_capital"], marker='o')

plt.axvline(2015, linestyle="--", color="red")

plt.title("Inequality in Capital Expenditure (Gini)")
plt.ylabel("Gini")

plt.grid(alpha=0.2)
plt.savefig("gini-captial.png",dpi=300)
plt.show()

from scipy.stats import ttest_ind

pre = res_df[res_df["year"] < 2015]["gini_capital"]
post = res_df[res_df["year"] >= 2015]["gini_capital"]

print(ttest_ind(pre, post))

# -------------------------
# PLOT 2: ENTROPY (CAPITAL)
# -------------------------
plt.figure(figsize=(5,5))
plt.plot(res_df["year"], res_df["entropy_capital"], marker='o')

plt.axvline(2015, linestyle="--", color="red")

plt.title("Diversification of Capital Expenditure (Entropy)")
plt.ylabel("Entropy")

plt.grid(alpha=0.2)
plt.savefig("entropy-captial.png",dpi=300)
plt.show()


