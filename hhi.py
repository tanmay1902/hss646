import pandas as pd
import numpy as np

# Load
df = pd.read_csv("HSS646 _ NitiAayog - Sum.DemandGrant.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Rename first columns
df.rename(columns={df.columns[0]: "category",
                   df.columns[1]: "ministry"}, inplace=True)

# -------------------------
# REMOVE COMMAS + CONVERT NUMBERS
# -------------------------
df = df.replace(',', '', regex=True)

# -------------------------
# IDENTIFY YEAR COLUMNS
# -------------------------
year_cols = df.columns[2:]

# -------------------------
# RESHAPE (LONG FORMAT)
# -------------------------
df_long = df.melt(id_vars=["category", "ministry"],
                  value_vars=year_cols,
                  var_name="year_type",
                  value_name="value")

# Extract year
df_long["year"] = df_long["year_type"].str.extract(r'(\d{4})').astype(float)

# Identify Revenue vs Capital
df_long["type"] = df_long["year_type"].apply(lambda x: "Revenue" if "Revenue" in x else "Capital")

# Convert value
df_long["value"] = pd.to_numeric(df_long["value"], errors='coerce')

# Drop NA
df_long = df_long.dropna()

# -------------------------
# CREATE TOTAL EXPENDITURE
# -------------------------
df_total = df_long.groupby(["year", "category", "ministry"])["value"].sum().reset_index()

print(df_total.head())


import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("HSS646 _ NitiAayog - Sum.DemandGrant.csv")
df.columns = df.columns.str.lower().str.strip()

year_col = [c for c in df.columns if "year" in c][0]
min_col = [c for c in df.columns if "ministry" in c or "demand" in c][0]
val_col = [c for c in df.columns if "total" in c or "exp" in c][0]

# Compute HHI
hhi_list = []

for year in df[year_col].unique():
    sub = df[df[year_col] == year]
    shares = sub[val_col] / sub[val_col].sum()
    hhi = (shares**2).sum()
    hhi_list.append((year, hhi))

hhi_df = pd.DataFrame(hhi_list, columns=["year", "HHI"])

# Plot
plt.figure(figsize=(8,5))
plt.plot(hhi_df["year"], hhi_df["HHI"], marker='o')
plt.axvline(2015, linestyle="--", color="red")

plt.title("Expenditure Concentration (HHI)")
plt.xlabel("Year")
plt.ylabel("HHI")

plt.show()


# Compute shares
df["share"] = df[val_col] / df.groupby(year_col)[val_col].transform("sum")

pivot = df.pivot(index=year_col, columns=min_col, values="share")

pivot.plot(figsize=(10,6))
plt.axvline(2015, linestyle="--", color="red")

plt.title("Ministry Share of Total Expenditure")
plt.ylabel("Share")

plt.show()


df["rank"] = df.groupby(year_col)[val_col].rank(ascending=False)

pivot_rank = df.pivot(index=year_col, columns=min_col, values="rank")

pivot_rank.plot(figsize=(10,6))
plt.gca().invert_yaxis()

plt.title("Ministry Ranking Over Time")
plt.ylabel("Rank (1 = highest)")

plt.show()



df["growth"] = df.groupby(min_col)[val_col].pct_change() * 100

pivot_growth = df.pivot(index=year_col, columns=min_col, values="growth")

pivot_growth.plot(figsize=(10,6))
plt.axhline(0, linestyle="--")

plt.title("Growth Rate of Expenditure (%)")

plt.show()


df["period"] = df[year_col].apply(lambda x: "Pre" if x < 2015 else "Post")

grouped = df.groupby([min_col, "period"])[val_col].mean().unstack()

grouped.plot(kind="bar", figsize=(10,6))

plt.title("Pre vs Post 2015 Comparison")

plt.show()

vol = df.groupby(min_col)[val_col].std().sort_values()

vol.plot(kind="bar")

plt.title("Volatility of Spending")

plt.show()

import numpy as np

year = df[year_col].max()
sub = df[df[year_col] == year]

values = np.sort(sub[val_col])
cum = np.cumsum(values) / values.sum()

plt.plot(np.linspace(0,1,len(cum)), cum)
plt.plot([0,1],[0,1], linestyle="--")

plt.title("Lorenz Curve of Expenditure")

plt.show()