import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings

warnings.filterwarnings("ignore")
FILE = r"C:\Users\SACHIN VERMA\OneDrive\Desktop\Data_Analyst_Internship\Day2\German_FinTechCompanies.csv"

print("=" * 60)
print("  STEP 1 — LOAD")
print("=" * 60)

df = pd.read_csv(FILE)

print(f"Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Columns        : {list(df.columns)}\n")
print("First 5 rows:")
print(df.head().to_string(index=False))
print("\n" + "=" * 60)
print("  STEP 2 — CLEAN")
print("=" * 60)

# 2a. Inspect raw dtypes & nulls
print("\nData types & null counts (before cleaning):")
info = pd.DataFrame({
    "dtype"   : df.dtypes,
    "nulls"   : df.isnull().sum(),
    "null_%"  : (df.isnull().mean() * 100).round(1),
})
print(info.to_string())

# 2b. Standardise column names  →  snake_case, no spaces
df.columns = (
    df.columns
      .str.strip()
      .str.lower()
      .str.replace(r"[\s/\-]+", "_", regex=True)
      .str.replace(r"[^\w]", "", regex=True)
)
print(f"\nCleaned column names: {list(df.columns)}")

# 2c. Drop fully-duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"\nDuplicate rows removed : {before - len(df)}")

# 2d. Strip whitespace from all string columns
str_cols = df.select_dtypes("object").columns
df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

# 2e. Coerce any "founded year / date" column to numeric if present
year_col = next((c for c in df.columns if "found" in c or "year" in c), None)
if year_col:
    df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
    print(f"'{year_col}' coerced to numeric.")

# 2f. Coerce any funding / amount column to numeric
money_cols = [c for c in df.columns if any(k in c for k in ("fund", "amount", "capital", "revenue"))]
for col in money_cols:
    df[col] = (
        df[col].astype(str)
               .str.replace(r"[€$£,\s]", "", regex=True)
               .pipe(pd.to_numeric, errors="coerce")
    )
    print(f"'{col}' coerced to numeric.")

# 2g. Fill / flag remaining nulls
null_summary = df.isnull().sum()
print(f"\nRemaining nulls per column:\n{null_summary[null_summary > 0].to_string()}")

# For categorical columns, fill NaN → "Unknown"
cat_cols = df.select_dtypes("object").columns
df[cat_cols] = df[cat_cols].fillna("Unknown")
title_keywords = ("city", "country", "location", "region", "state")
for col in df.select_dtypes("object").columns:
    if any(k in col for k in title_keywords):
        df[col] = df[col].str.title()
    else:
        # collapse multiple internal spaces to one
        df[col] = df[col].str.replace(r"\s+", " ", regex=True)

numeric_cols = df.select_dtypes(np.number).columns.tolist()
outlier_mask = pd.Series(False, index=df.index)

print("\nOutlier detection (IQR ×3):")
for col in numeric_cols:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        continue
    lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
    col_outliers = (df[col] < lower) | (df[col] > upper)
    n = col_outliers.sum()
    if n:
        print(f"  '{col}': {n} outlier(s) outside [{lower:.1f}, {upper:.1f}]")
    outlier_mask |= col_outliers

df_clean   = df[~outlier_mask].copy()   
df_outliers = df[outlier_mask].copy()   
print(f"\nRows kept after outlier removal : {len(df_clean):,}")
print(f"Outlier rows separated          : {len(df_outliers):,}")

# 2j. Reset index after all row-level removals
df_clean = df_clean.reset_index(drop=True)
CLEAN_FILE    = "German_FinTechCompanies_cleaned.csv"
OUTLIER_FILE  = "German_FinTechCompanies_outliers.csv"

df_clean.to_csv(CLEAN_FILE, index=False, encoding="utf-8-sig")
print(f"\nClean dataset saved  → {CLEAN_FILE}  ({len(df_clean):,} rows, {df_clean.shape[1]} cols)")

if len(df_outliers):
    df_outliers.to_csv(OUTLIER_FILE, index=False, encoding="utf-8-sig")
    print(f"Outlier rows saved   → {OUTLIER_FILE}  ({len(df_outliers):,} rows)")

# Show a before/after cleaning summary
print("\n── Before vs After Cleaning ──")
summary = pd.DataFrame({
    "Before" : [len(df) + (before - len(df)), df.isnull().sum().sum(), before - len(df)],
    "After"  : [len(df_clean), df_clean.isnull().sum().sum(), 0],
}, index=["Total rows", "Null values", "Duplicate rows"])
print(summary.to_string())

# Use df_clean for all downstream analysis
df = df_clean

print("\nDataset is clean ✓")
print("\n" + "=" * 60)
print("  STEP 3 — EXPLORE")
print("=" * 60)

# 3a. Basic stats on numeric columns
print("\nNumeric summary:")
print(df.describe().T.round(2).to_string())

# 3b. Top categories for each object column
print("\n--- Top-5 values per categorical column ---")
for col in df.select_dtypes("object").columns:
    vc = df[col].value_counts().head(5)
    print(f"\n[{col}]")
    print(vc.to_string())
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("German FinTech Companies — EDA", fontsize=16, fontweight="bold")

# Plot 1 — Founded year distribution (if column exists)
ax = axes[0, 0]
if year_col and df[year_col].notna().any():
    df[year_col].dropna().astype(int).value_counts().sort_index().plot(
        kind="bar", ax=ax, color="steelblue", edgecolor="white"
    )
    ax.set_title(f"Companies by {year_col}")
    ax.set_xlabel("Year")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
else:
    ax.text(0.5, 0.5, "No year column found", ha="center", va="center")
    ax.set_title("Founded Year")

# Plot 2 — Top category column (first object col that isn't name/url)
skip_keywords = ("name", "url", "link", "website", "description", "id")
cat_plot_col = next(
    (c for c in df.select_dtypes("object").columns
     if not any(k in c for k in skip_keywords)),
    None
)
ax = axes[0, 1]
if cat_plot_col:
    top = df[cat_plot_col].value_counts().head(10)
    top.plot(kind="barh", ax=ax, color="coral", edgecolor="white")
    ax.set_title(f"Top 10 — {cat_plot_col}")
    ax.set_xlabel("Count")
    ax.invert_yaxis()
else:
    ax.text(0.5, 0.5, "No suitable column", ha="center", va="center")

# Plot 3 — Second categorical column (e.g., city, segment)
cat_cols_list = [
    c for c in df.select_dtypes("object").columns
    if not any(k in c for k in skip_keywords) and c != cat_plot_col
]
ax = axes[1, 0]
if cat_cols_list:
    second_col = cat_cols_list[0]
    top2 = df[second_col].value_counts().head(10)
    top2.plot(kind="barh", ax=ax, color="mediumseagreen", edgecolor="white")
    ax.set_title(f"Top 10 — {second_col}")
    ax.set_xlabel("Count")
    ax.invert_yaxis()
else:
    ax.text(0.5, 0.5, "No suitable column", ha="center", va="center")

# Plot 4 — Numeric column histogram (first money/funding col, else any numeric)
ax = axes[1, 1]
num_col = (money_cols or df.select_dtypes(np.number).columns.tolist())
num_col = next(iter(num_col), None)
if num_col and df[num_col].notna().any():
    vals = df[num_col].dropna()
    # Use log scale if range is huge
    if vals.max() / (vals.min() + 1) > 1000:
        vals = np.log1p(vals)
        label = f"log1p({num_col})"
    else:
        label = num_col
    ax.hist(vals, bins=30, color="mediumpurple", edgecolor="white")
    ax.set_title(f"Distribution — {label}")
    ax.set_xlabel(label)
    ax.set_ylabel("Frequency")
else:
    ax.text(0.5, 0.5, "No numeric column found", ha="center", va="center")

plt.tight_layout()
plt.savefig("fintech_plots.png", dpi=150, bbox_inches="tight")
print("\nPlot saved → fintech_plots.png")
print("\n" + "=" * 60)
print("  STEP 4 — KEY INSIGHTS")
print("=" * 60)
print(f"Total companies        : {len(df):,}")

if year_col and df[year_col].notna().any():
    peak_year = int(df[year_col].value_counts().idxmax())
    print(f"Peak founding year     : {peak_year}")
    print(f"Earliest company       : {int(df[year_col].min())}")
    print(f"Most recent company    : {int(df[year_col].max())}")

if cat_plot_col:
    top_cat = df[cat_plot_col].value_counts().idxmax()
    top_pct = df[cat_plot_col].value_counts(normalize=True).max() * 100
    print(f"Dominant {cat_plot_col:<15}: {top_cat} ({top_pct:.1f}%)")

if money_cols:
    for col in money_cols:
        s = df[col].dropna()
        if len(s):
            print(f"\n[{col}]")
            print(f"  Median : {s.median():,.0f}")
            print(f"  Mean   : {s.mean():,.0f}")
            print(f"  Max    : {s.max():,.0f}")

print("\nDone ✓")
