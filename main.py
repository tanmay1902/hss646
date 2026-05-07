import pandas as pd
import matplotlib.pyplot as plt

# Dark theme
plt.style.use("dark_background")

# Custom colors
BLUE = "#00BFFF"
LIGHT_BLUE = "#66CCFF"


gdp = pd.read_csv("gdp.csv")

plt.figure(figsize=(10,6))
plt.plot(gdp["year"], gdp["gdp"], marker='o')

# Highlight NITI (2015)
plt.axvspan(2015, gdp["year"].max(), alpha=0.2)

plt.title("India GDP Trend (Current Prices)", fontsize=14)
plt.xlabel("Year")
plt.ylabel("GDP (₹ crore)")

plt.show()

exp = pd.read_csv("exp.csv")

plt.figure(figsize=(10,6))
plt.plot(exp["year"], exp["expenditure"], marker='o')

# NITI highlight
plt.axvspan(2015, exp["year"].max(), alpha=0.2)

plt.title("Government Expenditure Trend", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Expenditure (₹ crore)")

plt.show()

df = pd.read_csv("ratio.csv")

plt.figure(figsize=(10,6))
plt.plot(df["year"], df["exp_gdp_ratio"], marker='o')

# Highlight post-2015
plt.axvspan(2015, df["year"].max(), alpha=0.2)

plt.title("Expenditure as % of GDP", fontsize=14)
plt.xlabel("Year")
plt.ylabel("% of GDP")

plt.show()