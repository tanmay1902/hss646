import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("clean_demandgrant.csv")

# -------------------------
# CLEAN (just in case)
# -------------------------
df = df.dropna(subset=["year", "ministry", "total"])

# -------------------------
# COMPUTE SHARE
# -------------------------
df["share"] = df["total"] / df.groupby("year")["total"].transform("sum")

# -------------------------
# SPLIT PERIODS
# -------------------------
pre = df[df["year"] < 2015]
post = df[df["year"] >= 2015]

# -------------------------
# VOLCANO DATA
# -------------------------
results = []

for ministry in df["ministry"].unique():

    pre_vals = pre[pre["ministry"] == ministry]["share"].dropna()
    post_vals = post[post["ministry"] == ministry]["share"].dropna()

    if len(pre_vals) > 1 and len(post_vals) > 1:

        # Mean difference
        print(f"Ministry: {ministry} | Post Val: {post_vals.mean()} | Pre Val: {pre_vals.mean()}")
        diff = post_vals.mean() - pre_vals.mean()

        # t-test (Welch)
        tstat, pval = ttest_ind(post_vals, pre_vals, equal_var=False)

        results.append([ministry, diff, pval])

res = pd.DataFrame(results, columns=["ministry", "diff", "pval"])

# -------------------------
# MULTIPLE TEST CORRECTION (FDR)
# -------------------------
res["p_adj"] = multipletests(res["pval"], method="fdr_bh")[1]

# Numerical stability
res["p_adj"] = res["p_adj"].clip(lower=1e-10)

# Transform
res["neglogp"] = -np.log10(res["p_adj"])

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
# VOLCANO PLOT
# -------------------------
'''plt.figure(figsize=(8,6))

# Color logic
colors = []
for _, row in res.iterrows():
    if row["p_adj"] < 0.05 and row["diff"] > 0:
        colors.append("#1f77b4")   # blue (increase)
    elif row["p_adj"] < 0.05 and row["diff"] < 0:
        colors.append("#d62728")   # red (decrease)
    else:
        colors.append("gray")

plt.scatter(res["diff"], res["neglogp"], c=colors, s=50, alpha=0.8)

# Reference lines
plt.axvline(0, linestyle="--", color="black", linewidth=1)
plt.axhline(-np.log10(0.05), linestyle="--", color="black", linewidth=1)

# Effect size threshold
effect_thresh = 0.02
plt.axvline(effect_thresh, linestyle=":", color="gray")
plt.axvline(-effect_thresh, linestyle=":", color="gray")

# -------------------------
# SMART LABELING
# -------------------------
for _, row in res.iterrows():

    #if (row["p_adj"] < 0.05) or (abs(row["diff"]) > effect_thresh):

        plt.text(
            row["diff"],
            row["neglogp"],
            row["ministry"],
            fontsize=6
        )

# -------------------------
# TITLES
# -------------------------
plt.title("Volcano Plot: Ministry Share Reallocation (Post vs Pre 2015)", fontsize=14)
plt.xlabel("Change in Share (Post − Pre)")
plt.ylabel("−log10(FDR-adjusted p-value)")

plt.grid(alpha=0.2)

plt.tight_layout()
plt.show()

# -------------------------
# SAVE RESULTS (IMPORTANT)
# -------------------------
res.sort_values("p_adj").to_csv("volcano_results.csv", index=False)

print("\nTop significant ministries:\n")
print(res.sort_values("p_adj").head(10))'''

# -------------------------
# VOLCANO PLOT (LEGEND + LABELS)
# -------------------------
plt.figure(figsize=(8,6))

# Classification
sig_increase = (res["p_adj"] < 0.05) & (res["diff"] > 0)
sig_decrease = (res["p_adj"] < 0.05) & (res["diff"] < 0)
not_sig = (res["p_adj"] >= 0.05)

# Plot groups
plt.scatter(
    res.loc[sig_increase, "diff"],
    res.loc[sig_increase, "neglogp"],
    color="#1f77b4",
    s=60,
    label="Significant Increase"
)

plt.scatter(
    res.loc[sig_decrease, "diff"],
    res.loc[sig_decrease, "neglogp"],
    color="#d62728",
    s=60,
    label="Significant Decrease"
)

plt.scatter(
    res.loc[not_sig, "diff"],
    res.loc[not_sig, "neglogp"],
    color="gray",
    s=50,
    alpha=0.6,
    label="Not Significant"
)

# Reference lines
plt.axvline(0, linestyle="--", color="black", linewidth=1)
plt.axhline(-np.log10(0.05), linestyle="--", color="black", linewidth=1)

# Effect threshold
effect_thresh = 0.02
plt.axvline(effect_thresh, linestyle=":", color="gray", linewidth=1)
plt.axvline(-effect_thresh, linestyle=":", color="gray", linewidth=1)

# -------------------------
# SMART LABELING (IMPORTANT)
# -------------------------
texts = []

for _, row in res.iterrows():

    # Label only important points
    #if (row["p_adj"] < 0.05) or (abs(row["diff"]) > effect_thresh):

        txt = plt.text(
            row["diff"],
            row["neglogp"],
            row["ministry"].replace("Ministry of ", ""),
            fontsize=10
        )
        texts.append(txt)

# OPTIONAL: avoid overlap (HIGHLY RECOMMENDED)
try:
    from adjustText import adjust_text
    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))
except:
    pass

plt.xlim(-0.1,0.2)
# -------------------------
# LEGEND
# -------------------------
plt.legend(frameon=False)

# -------------------------
# TITLES
# -------------------------
plt.title("Ministry Share Reallocation (Post vs Pre 2015)", fontsize=14)
plt.xlabel("Change in Share (Post − Pre)")
plt.ylabel("−log10(p-value)")

plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("ministry-share-importance.png",dpi=300)
plt.show()