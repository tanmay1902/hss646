import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

# -------------------------
# LOAD MAIN DATA
# -------------------------
df = pd.read_csv("final_dataset.csv")

# OPTIONAL: load your extra CSVs
df_extra1 = pd.read_csv("HSS646 _ NitiAayog - EXTRA SAVING DRAFTS.csv")
df_extra2 = pd.read_csv("HSS646 _ NitiAayog - Sum.DemandGrant.csv")

# -------------------------
# INFLATION ADJUSTMENT
# -------------------------
df["gdp_real"] = df["gdp_nominal"] / (df["deflator"] / 100)
df["exp_real"] = df["expenditure_nominal"] / (df["deflator"] / 100)
df["exp_gdp_ratio"] = (df["exp_real"] / df["gdp_real"]) * 100

# -------------------------
# NATURE STYLE
# -------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "font.family": "serif",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False
})

df["time"] = range(len(df))
df["post"] = (df["year"] >= 2015).astype(int)
df["time_post"] = df["time"] * df["post"]

X = sm.add_constant(df[["time", "post", "time_post"]])


def add_confidence_band(model, X, ax, color):
    pred = model.get_prediction(X)
    pred_summary = pred.summary_frame(alpha=0.05)

    ax.fill_between(
        df["year"],
        pred_summary["mean_ci_lower"],
        pred_summary["mean_ci_upper"],
        color=color,
        alpha=0.2
    )
    
plt.figure(figsize=(8,5))
plt.plot(df["year"], df["exp_gdp_ratio"], marker='o')
plt.title("Expenditure / GDP")
plt.xlabel("Year")
plt.ylabel("%")
plt.show()

fig, ax = plt.subplots(figsize=(8,5))

ax.plot(df["year"], df["exp_gdp_ratio"], color="black", linewidth=2)

ax.axvline(2015, linestyle="--", color="gray")

ax.set_title("Government Expenditure as % of GDP")
ax.set_xlabel("Year")
ax.set_ylabel("% of GDP")

plt.tight_layout()
plt.show()

# Fit model
y = df["exp_gdp_ratio"]
model = sm.OLS(y, X).fit()

df["pred"] = model.predict(X)

fig, ax = plt.subplots(figsize=(9,5))

# Actual
ax.scatter(df["year"], df["exp_gdp_ratio"], color="black", label="Observed")

# Fit
ax.plot(df["year"], df["pred"], color="blue", linewidth=2, label="ITS Fit")

# Confidence band
add_confidence_band(model, X, ax, "blue")

# NITI break
ax.axvline(2015, linestyle="--", color="red")
ax.text(2015, max(df["exp_gdp_ratio"]), "NITI (2015)", color="red")

ax.set_title("Interrupted Time Series: Expenditure / GDP")
ax.set_xlabel("Year")
ax.set_ylabel("% of GDP")

ax.legend()
plt.tight_layout()
plt.show()

y_gdp = df["gdp_real"]
model_gdp = sm.OLS(y_gdp, X).fit()

df["gdp_pred"] = model_gdp.predict(X)

fig, ax = plt.subplots(figsize=(9,5))

ax.scatter(df["year"], df["gdp_real"], color="black", label="Observed")
ax.plot(df["year"], df["gdp_pred"], color="blue", label="Fit")

add_confidence_band(model_gdp, X, ax, "blue")

ax.axvline(2015, linestyle="--", color="red")

ax.set_title("GDP with Structural Break")
ax.set_xlabel("Year")
ax.set_ylabel("Real GDP")

ax.legend()
plt.tight_layout()
plt.show()