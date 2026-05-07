import pandas as pd
import numpy as np

# -------------------------
# LOAD RAW FILE (NO HEADER)
# -------------------------
raw = pd.read_csv("HSS646 _ NitiAayog - Sum.DemandGrant.csv", header=None)

# -------------------------
# EXTRACT HEADER ROWS
# -------------------------
years = raw.iloc[0]     # year row
types = raw.iloc[1]     # Revenue / Capital row

# Actual data
df = raw.iloc[2:].copy().reset_index(drop=True)

# -------------------------
# BUILD CLEAN COLUMN NAMES
# -------------------------
new_cols = []
current_year = None

for y, t in zip(years, types):

    # Detect year
    if pd.notna(y) and str(y).strip() != "":
        current_year = str(y).strip()[:4]

    # Assign column names
    if "Revenue" in str(t):
        new_cols.append(f"{current_year}_revenue")
    elif "Capital" in str(t):
        new_cols.append(f"{current_year}_capital")
    else:
        new_cols.append(t)

df.columns = new_cols

# -------------------------
# FIX CATEGORY + MINISTRY
# -------------------------
df.rename(columns={
    df.columns[0]: "category",
    df.columns[1]: "ministry"
}, inplace=True)

# Forward fill category
df["category"] = df["category"].ffill()

# Remove junk rows
df = df[df["ministry"].notna()]
df = df[~df["ministry"].astype(str).str.contains("Based On|All figures", na=False)]

# -------------------------
# CLEAN VALUES
# -------------------------
df = df.replace(',', '', regex=True)
df = df.replace('-', np.nan)

# -------------------------
# RESHAPE (LONG FORMAT)
# -------------------------
df_long = df.melt(
    id_vars=["category", "ministry"],
    var_name="year_type",
    value_name="value"
)

# Split year + type
df_long[["year", "type"]] = df_long["year_type"].str.split("_", expand=True)

# Convert types
df_long["year"] = pd.to_numeric(df_long["year"], errors='coerce')
df_long["value"] = pd.to_numeric(df_long["value"], errors='coerce')

# Drop invalid rows
df_long = df_long.dropna(subset=["year", "type", "value"])

# -------------------------
# CREATE FINAL DATASET
# -------------------------
df_final = df_long.pivot_table(
    index=["year", "category", "ministry"],
    columns="type",
    values="value",
    aggfunc="sum"
).reset_index()

# Ensure columns exist
if "revenue" not in df_final.columns:
    df_final["revenue"] = 0

if "capital" not in df_final.columns:
    df_final["capital"] = 0

# Fill missing
df_final["revenue"] = df_final["revenue"].fillna(0)
df_final["capital"] = df_final["capital"].fillna(0)

# Total expenditure
df_final["total"] = df_final["revenue"] + df_final["capital"]

# Sort for clarity
df_final = df_final.sort_values(["year", "category", "ministry"])

# -------------------------
# SAVE CLEAN DATA
# -------------------------
df_final.to_csv("clean_demandgrant.csv", index=False)

# -------------------------
# PRINT SUMMARY
# -------------------------
print("\n✅ CLEANING COMPLETE\n")
print(df_final.head())
print("\nShape:", df_final.shape)
print("\nColumns:", df_final.columns)