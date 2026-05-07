import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("final_dataset.csv")

# -------------------------
# INFLATION ADJUSTMENT
# -------------------------
df["gdp_real"] = df["gdp_nominal"] / (df["deflator"] / 100)
df["exp_real"] = df["expenditure_nominal"] / (df["deflator"] / 100)

df["exp_gdp_ratio"] = (df["exp_real"] / df["gdp_real"]) * 100

# -------------------------
# BEAUTIFUL BLUE PALETTE
# -------------------------
bg_color = "#F5F9FF"        # soft blue background
line_main = "#1f77b4"       # deep blue
line_secondary = "#5dade2"  # light blue
highlight_color = "#d6eaf8" # NITI region

plt.rcParams.update({
    "figure.facecolor": bg_color,
    "axes.facecolor": bg_color,
    "axes.edgecolor": "#2c3e50",
    "axes.labelcolor": "#2c3e50",
    "xtick.color": "#2c3e50",
    "ytick.color": "#2c3e50",
    "font.size": 12
})

# -------------------------
# 1. REAL GDP TREND
# -------------------------
plt.figure(figsize=(10,6))

plt.plot(df["year"], df["gdp_real"], color=line_main, linewidth=3, marker='o')

# Highlight NITI
plt.axvspan(2015, df["year"].max(), color=highlight_color, alpha=0.5)

plt.title("Real GDP Trend (Inflation Adjusted)", fontsize=16)
plt.xlabel("Year")
plt.ylabel("GDP (₹ crore, real)")

plt.text(2015.2, max(df["gdp_real"])*0.9, "NITI Aayog (2015)", color="#34495e")

plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# -------------------------
# 2. REAL EXPENDITURE TREND
# -------------------------
plt.figure(figsize=(10,6))

plt.plot(df["year"], df["exp_real"], color=line_secondary, linewidth=3, marker='o')

plt.axvspan(2015, df["year"].max(), color=highlight_color, alpha=0.5)

plt.title("Real Government Expenditure", fontsize=16)
plt.xlabel("Year")
plt.ylabel("Expenditure (₹ crore, real)")

plt.text(2015.2, max(df["exp_real"])*0.9, "NITI Aayog (2015)", color="#34495e")

plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# -------------------------
# 3. EXPENDITURE / GDP (KEY PLOT)
# -------------------------
plt.figure(figsize=(10,6))

plt.plot(df["year"], df["exp_gdp_ratio"], color="#2e86c1", linewidth=3, marker='o')

plt.axvspan(2015, df["year"].max(), color=highlight_color, alpha=0.5)

plt.title("Government Expenditure as % of GDP (Real)", fontsize=16)
plt.xlabel("Year")
plt.ylabel("% of GDP")

plt.text(2015.2, max(df["exp_gdp_ratio"])*0.95, "Post-2015", color="#34495e")

plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

import statsmodels.api as sm

# Time variable
df["time"] = range(len(df))

# Post dummy (2015 onwards)
df["post"] = (df["year"] >= 2015).astype(int)

# Interaction term (slope change)
df["time_post"] = df["time"] * df["post"]


# Regression for GDP
X = df[["time", "post", "time_post"]]
X = sm.add_constant(X)

y = df["gdp_real"]

model_gdp = sm.OLS(y, X).fit()

print(model_gdp.summary())

plt.figure(figsize=(10,6))

# Actual
plt.plot(df["year"], df["gdp_real"], color="#1f77b4", marker='o', label="Actual")

# Predicted
df["gdp_pred"] = model_gdp.predict(X)
plt.plot(df["year"], df["gdp_pred"], linestyle='--', color="#2e86c1", label="Fitted")

# Highlight NITI
plt.axvspan(2015, df["year"].max(), color="#d6eaf8", alpha=0.5)

plt.title("GDP Trend with Structural Break (2015)", fontsize=16)
plt.xlabel("Year")
plt.ylabel("Real GDP")

plt.legend()
plt.grid(alpha=0.2)
plt.show()

# Regression for ratio
y2 = df["exp_gdp_ratio"]

model_ratio = sm.OLS(y2, X).fit()

print(model_ratio.summary())

plt.figure(figsize=(10,6))

# Actual
plt.plot(df["year"], df["exp_gdp_ratio"], marker='o', label="Actual", color="#2e86c1")

# Predicted
df["ratio_pred"] = model_ratio.predict(X)
plt.plot(df["year"], df["ratio_pred"], linestyle='--', label="ITS Fit", color="#5dade2")

# Highlight
plt.axvspan(2015, df["year"].max(), color="#d6eaf8", alpha=0.5)

plt.title("ITS: Expenditure as % of GDP", fontsize=16)
plt.xlabel("Year")
plt.ylabel("% of GDP")

plt.legend()
plt.grid(alpha=0.2)
plt.show()

print(model_gdp.summary())