import pandas as pd
import numpy as np

# -------------------------
# LOAD RAW FILE (NO HEADER)
# -------------------------
raw = pd.read_csv("HSS646 _ NitiAayog - EXTRA SAVING DRAFTS.csv", header=None)

# -------------------------
# FIND SECOND HEADER (FULL DATA BLOCK)
# -------------------------
header_row = None

for i in range(len(raw)):
    row = raw.iloc[i].astype(str)
    if row.str.contains("2014-2015").any():
        header_row = i
        break

print("Header found at row:", header_row)

# -------------------------
# EXTRACT HEADER STRUCTURE
# -------------------------
years = raw.iloc[header_row]
types = raw.iloc[header_row + 1]

# Actual data
df = raw.iloc[header_row + 2:].copy().reset_index(drop=True)

# -------------------------
# BUILD CLEAN COLUMN NAMES
# -------------------------
new_cols = []
current_year = None

for y, t in zip(years, types):

    if pd.notna(y) and str(y).strip() != "":
        current_year = str(y).strip()[:4]

    if "Revenue" in str(t):
        new_cols.append(f"{current_year}_revenue")
    elif "Capital" in str(t):
        new_cols.append(f"{current_year}_capital")
    else:
        new_cols.append(t)

df.columns = new_cols

# -------------------------
# REMOVE FULLY EMPTY COLUMNS
# -------------------------
df = df.dropna(axis=1, how='all')

# -------------------------
# DETECT CATEGORY + MINISTRY (ROBUST)
# -------------------------
cols = [str(c) for c in df.columns]

# Find ministry column safely
ministry_candidates = [i for i, c in enumerate(cols) if "ministry" in c.lower()]

if len(ministry_candidates) == 0:
    raise ValueError("Ministry column not found")

ministry_idx = ministry_candidates[0]

# Category is previous column
category_idx = ministry_idx - 1

# Rename properly
df.rename(columns={
    df.columns[category_idx]: "category",
    df.columns[ministry_idx]: "ministry"
}, inplace=True)

print("\nDetected Columns:")
print("Category:", df.columns[category_idx])
print("Ministry:", df.columns[ministry_idx])

# Forward fill category
df["category"] = df["category"].ffill()

# -------------------------
# REMOVE JUNK ROWS
# -------------------------
df = df[df["ministry"].notna()]
df = df[~df["ministry"].astype(str).str.contains("Based On|All figures", na=False)]

# -------------------------
# CLEAN VALUES
# -------------------------
df = df.replace(',', '', regex=True)
df = df.replace('-', np.nan)

# -------------------------
# RESHAPE TO LONG FORMAT
# -------------------------
df_long = df.melt(
    id_vars=["category", "ministry"],
    var_name="year_type",
    value_name="value"
)

# Split into year + type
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

# Total
df_final["total"] = df_final["revenue"] + df_final["capital"]

# Sort
df_final = df_final.sort_values(["year", "category", "ministry"])

# -------------------------
# SAVE CLEAN DATA
# -------------------------
df_final.to_csv("clean_savings.csv", index=False)

# -------------------------
# OUTPUT SUMMARY
# -------------------------
print("\n✅ CLEANING COMPLETE\n")
print(df_final.head())
print("\nShape:", df_final.shape)
print("\nYears:", int(df_final["year"].min()), "to", int(df_final["year"].max()))