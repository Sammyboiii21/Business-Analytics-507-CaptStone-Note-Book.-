# %% Cell 1
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from IPython.display import display

pd.set_option("display.max_columns", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

FOCUS_STATES = ["Washington", "California", "Massachusetts"]
SELECTED_CATEGORIES = ["AI publications", "AI patents"]
GROUP_ORDER = ["GenAI Contenders", "Global Big Tech", "S&P 500", "Other AI-active companies"]


def comma_format(x, pos=None):
    return f"{x:,.0f}"


def pct_format(x, pos=None):
    return f"{x:,.0f}%"


def clean_axes(ax):
    """Apply consistent chart formatting using the matplotlib Axes interface."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return ax


def find_data_files():
    """Find and, if needed, extract the CSET/ETO data zip without recursively scanning unrelated folders."""
    cwd = Path.cwd()
    zip_candidates = [
        cwd / "parat_data_20251014.zip",
        cwd / "parat_data.zip",
        Path("/mnt/data/parat_data_20251014.zip"),
        Path("/mnt/data/parat_data.zip"),
    ]
    extract_dir = cwd / "parat_data_extract"

    direct_core_candidates = [
        cwd / "core.csv",
        cwd / "parat_data_20251014" / "core.csv",
        cwd / "parat_data_20241216" / "core.csv",
        extract_dir / "parat_data_20251014" / "core.csv",
        extract_dir / "parat_data_20241216" / "core.csv",
    ]
    direct_yearly_candidates = [
        cwd / "yearly_publication_counts.csv",
        cwd / "parat_data_20251014" / "yearly_publication_counts.csv",
        cwd / "parat_data_20241216" / "yearly_publication_counts.csv",
        extract_dir / "parat_data_20251014" / "yearly_publication_counts.csv",
        extract_dir / "parat_data_20241216" / "yearly_publication_counts.csv",
    ]
    existing_core = next((p for p in direct_core_candidates if p.exists()), None)
    existing_yearly = next((p for p in direct_yearly_candidates if p.exists()), None)
    if existing_core and existing_yearly:
        return existing_core, existing_yearly, "existing extracted data folder"

    data_zip = next((p for p in zip_candidates if p.exists()), None)
    if data_zip is None:
        raise FileNotFoundError(
            "Could not find parat_data_20251014.zip or parat_data.zip. "
            "Place the CSET/ETO data zip in the same folder as this notebook and rerun."
        )
    extract_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(data_zip, "r") as zf:
        zf.extractall(extract_dir)
    # After extraction, check only the expected folders and then fall back to the extraction folder.
    core_matches = [p for p in direct_core_candidates if p.exists()] or list(extract_dir.rglob("core.csv"))
    yearly_matches = [p for p in direct_yearly_candidates if p.exists()] or list(extract_dir.rglob("yearly_publication_counts.csv"))
    if not core_matches or not yearly_matches:
        raise FileNotFoundError("The data zip did not contain core.csv and yearly_publication_counts.csv.")
    return core_matches[0], yearly_matches[0], data_zip.name


core_path, yearly_path, source_label = find_data_files()
print(f"Data source found: {source_label}")
print(f"core.csv path: {core_path}")
print(f"yearly_publication_counts.csv path: {yearly_path}")

# %% Cell 2
core_df = pd.read_csv(core_path)
yearly_publication_counts_df = pd.read_csv(yearly_path)

print(f"core_df shape: {core_df.shape[0]:,} rows x {core_df.shape[1]:,} columns")
print(f"yearly_publication_counts_df shape: {yearly_publication_counts_df.shape[0]:,} rows x {yearly_publication_counts_df.shape[1]:,} columns")

display(core_df.head(3))
display(yearly_publication_counts_df.head(3))

# %% Cell 3
# Approved external benchmark from NCSES/Census 2023 Table 5, reproduced in the Phase 2 proposal.
# Values are all business R&D performed in the state, in millions of U.S. dollars.
state_rd_df = pd.DataFrame({
    "state_std": ["California", "Washington", "Massachusetts"],
    "rd_year": [2023, 2023, 2023],
    "all_business_rd_millions_usd": [248_556, 53_321, 52_452],
    "rd_quality_flag": ["NCSES/Census 2023 Table 5", "NCSES/Census 2023 Table 5", "NCSES/Census 2023 Table 5"],
})
state_rd_df["all_business_rd_billions_usd"] = state_rd_df["all_business_rd_millions_usd"] / 1_000

display(state_rd_df)

# %% Cell 4
def standardize_state(value):
    """Trim state/province text and standardize the focus-state labels used in the analysis."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    focus_map = {
        "washington": "Washington",
        "wa": "Washington",
        "california": "California",
        "ca": "California",
        "massachusetts": "Massachusetts",
        "ma": "Massachusetts",
    }
    return focus_map.get(text.lower(), text)


def assign_company_group(groups):
    """Create a mutually exclusive company group to avoid double-counting multi-group companies."""
    group_text = "" if pd.isna(groups) else str(groups)
    if "GenAI Contenders" in group_text:
        return "GenAI Contenders"
    if "Global Big Tech" in group_text:
        return "Global Big Tech"
    if "S&P 500" in group_text:
        return "S&P 500"
    return "Other AI-active companies"

core_clean_df = core_df.copy()
core_clean_df["state_std"] = core_clean_df["State/province"].apply(standardize_state)
core_clean_df["state_focus_group"] = np.where(
    core_clean_df["state_std"].isin(FOCUS_STATES),
    core_clean_df["state_std"],
    "Other",
)
core_clean_df["company_group_flag"] = core_clean_df["Groups"].apply(assign_company_group)

# Validation checks before the merge.
assert core_clean_df["ID"].is_unique, "core_df.ID should be unique."
missing_ids = set(yearly_publication_counts_df["ID"]) - set(core_clean_df["ID"])
assert not missing_ids, f"Some yearly IDs are missing from core_df: {list(missing_ids)[:5]}"
assert yearly_publication_counts_df.duplicated(["ID", "Dataset", "Category", "Year"]).sum() == 0, "Unexpected duplicate yearly metric rows."

metadata_cols = ["ID", "Country", "State/province", "state_std", "state_focus_group", "Groups", "company_group_flag", "Sector"]
cset_full_df = yearly_publication_counts_df.merge(
    core_clean_df[metadata_cols],
    on="ID",
    how="left",
    validate="many_to_one",
)

assert cset_full_df["Country"].notna().all(), "Every yearly row should receive company metadata after the ID join."

analysis_df = cset_full_df.loc[
    (cset_full_df["Year"] >= 2015)
    & (cset_full_df["Complete"])
    & (cset_full_df["Category"].isin(SELECTED_CATEGORIES))
].copy()

state_analysis_df = analysis_df.loc[
    (analysis_df["Country"] == "United States")
    & (analysis_df["state_std"].isin(FOCUS_STATES))
].copy()

print(f"Joined CSET table: {cset_full_df.shape[0]:,} rows")
print(f"Primary analysis rows after Complete=True and selected categories: {analysis_df.shape[0]:,}")
print(f"State peer-comparison rows: {state_analysis_df.shape[0]:,}")

display(core_clean_df["company_group_flag"].value_counts().rename_axis("company_group_flag").reset_index(name="company_count"))
display(core_clean_df.loc[(core_clean_df["Country"] == "United States") & (core_clean_df["state_std"].isin(FOCUS_STATES))]
        .groupby("state_std", as_index=False)["ID"].nunique()
        .rename(columns={"ID": "company_count"}))

# %% Cell 5
# Completeness audit for the two primary metrics.
completeness_audit = (
    cset_full_df.loc[cset_full_df["Category"].isin(SELECTED_CATEGORIES)]
    .groupby(["Category", "Year"], as_index=False)
    .agg(all_rows_complete=("Complete", "all"), rows=("ID", "count"))
)
completeness_pivot = completeness_audit.pivot(index="Year", columns="Category", values="all_rows_complete")
print("Completeness by year for selected metrics. True means every row in that metric/year is materially complete.")
display(completeness_pivot)

latest_complete_years = (
    completeness_audit.loc[completeness_audit["all_rows_complete"]]
    .groupby("Category", as_index=False)["Year"]
    .max()
    .rename(columns={"Year": "latest_complete_year"})
)
display(latest_complete_years)

# %% Cell 6
# Shared state/year summaries used by several figures.
state_metric_summary_df = (
    state_analysis_df
    .groupby(["state_std", "Dataset", "Category", "Year"], as_index=False)["Value"]
    .sum()
    .rename(columns={"Value": "annual_state_metric_total"})
)

state_publications_df = state_metric_summary_df.loc[state_metric_summary_df["Category"] == "AI publications"].copy()
state_patents_df = state_metric_summary_df.loc[state_metric_summary_df["Category"] == "AI patents"].copy()

def start_end_growth(df, metric_name):
    first_year = int(df["Year"].min())
    last_year = int(df["Year"].max())
    first = df.loc[df["Year"] == first_year, ["state_std", "annual_state_metric_total"]].rename(columns={"annual_state_metric_total": "start_value"})
    last = df.loc[df["Year"] == last_year, ["state_std", "annual_state_metric_total"]].rename(columns={"annual_state_metric_total": "end_value"})
    out = first.merge(last, on="state_std", how="outer").fillna(0)
    out["metric"] = metric_name
    out["start_year"] = first_year
    out["end_year"] = last_year
    out["absolute_change"] = out["end_value"] - out["start_value"]
    out["percent_change"] = np.where(out["start_value"] > 0, (out["end_value"] / out["start_value"] - 1) * 100, np.nan)
    return out[["metric", "state_std", "start_year", "start_value", "end_year", "end_value", "absolute_change", "percent_change"]]

state_growth_summary = pd.concat([
    start_end_growth(state_publications_df, "AI publications"),
    start_end_growth(state_patents_df, "AI patents"),
], ignore_index=True)

display(state_growth_summary.sort_values(["metric", "state_std"]))

# %% Cell 7
# Figure 1. Annual AI publication trend by headquarters state.
fig, ax = plt.subplots(figsize=(9.5, 5.3))
for state in FOCUS_STATES:
    chart_df = state_publications_df.loc[state_publications_df["state_std"] == state].sort_values("Year")
    ax.plot(chart_df["Year"], chart_df["annual_state_metric_total"], marker="o", linewidth=2, label=state)
    last = chart_df.iloc[-1]
    ax.annotate(f"{state}: {last['annual_state_metric_total']:,.0f}",
                xy=(last["Year"], last["annual_state_metric_total"]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)

ax.set_title("Figure 1. Annual AI publications by headquarters state", loc="left", fontsize=14, pad=12)
ax.set_xlabel("Year")
ax.set_ylabel("AI publications")
ax.yaxis.set_major_formatter(FuncFormatter(comma_format))
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend(title="Headquarters state", frameon=False)
clean_axes(ax)
fig.tight_layout()
plt.show()

# %% Cell 8
# Figure 2. Annual AI patent trend by headquarters state.
fig, ax = plt.subplots(figsize=(9.5, 5.3))
for state in FOCUS_STATES:
    chart_df = state_patents_df.loc[state_patents_df["state_std"] == state].sort_values("Year")
    ax.plot(chart_df["Year"], chart_df["annual_state_metric_total"], marker="o", linewidth=2, label=state)
    last = chart_df.iloc[-1]
    ax.annotate(f"{state}: {last['annual_state_metric_total']:,.0f}",
                xy=(last["Year"], last["annual_state_metric_total"]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)

ax.set_title("Figure 2. Annual AI patents by headquarters state", loc="left", fontsize=14, pad=12)
ax.set_xlabel("Year")
ax.set_ylabel("AI patents")
ax.yaxis.set_major_formatter(FuncFormatter(comma_format))
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend(title="Headquarters state", frameon=False)
clean_axes(ax)
fig.tight_layout()
plt.show()

# %% Cell 9
# Figure 3. Indexed AI publication growth by mutually exclusive company group.
publication_group_df = (
    analysis_df.loc[analysis_df["Category"] == "AI publications"]
    .groupby(["company_group_flag", "Year"], as_index=False)["Value"]
    .sum()
    .rename(columns={"Value": "ai_publications"})
)

baseline_year = int(publication_group_df["Year"].min())
baseline_df = publication_group_df.loc[publication_group_df["Year"] == baseline_year, ["company_group_flag", "ai_publications"]].rename(columns={"ai_publications": "baseline_publications"})
publication_group_index_df = publication_group_df.merge(baseline_df, on="company_group_flag", how="left")
publication_group_index_df["indexed_growth"] = publication_group_index_df["ai_publications"] / publication_group_index_df["baseline_publications"] * 100

fig, ax = plt.subplots(figsize=(9.5, 5.3))
for group in GROUP_ORDER:
    chart_df = publication_group_index_df.loc[publication_group_index_df["company_group_flag"] == group].sort_values("Year")
    ax.plot(chart_df["Year"], chart_df["indexed_growth"], marker="o", linewidth=2, label=group)
    last = chart_df.iloc[-1]
    ax.annotate(f"{group}: {last['indexed_growth']:,.0f}",
                xy=(last["Year"], last["indexed_growth"]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)

ax.set_title("Figure 3. Indexed AI publication growth by company group", loc="left", fontsize=14, pad=12)
ax.set_xlabel("Year")
ax.set_ylabel(f"Indexed AI publications ({baseline_year} = 100)")
ax.yaxis.set_major_formatter(FuncFormatter(comma_format))
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend(title="Mutually exclusive group", frameon=False)
clean_axes(ax)
fig.tight_layout()
plt.show()

# Compact supporting table for interpretation.
group_growth_summary = (
    publication_group_index_df.loc[publication_group_index_df["Year"] == publication_group_index_df["Year"].max(),
                                   ["company_group_flag", "baseline_publications", "ai_publications", "indexed_growth"]]
    .assign(percent_change=lambda d: d["indexed_growth"] - 100)
    .sort_values("indexed_growth", ascending=False)
)
display(group_growth_summary)

# %% Cell 10
# Figure 4. Recent AI publication growth by sector and state with a small-N threshold.
state_sector_year_df = (
    state_analysis_df.loc[state_analysis_df["Category"] == "AI publications"]
    .groupby(["state_std", "Sector", "Year"], as_index=False)["Value"]
    .sum()
    .rename(columns={"Value": "ai_publications"})
)

baseline_sector_df = (
    state_sector_year_df.loc[state_sector_year_df["Year"].between(2015, 2017)]
    .groupby(["state_std", "Sector"], as_index=False)["ai_publications"]
    .mean()
    .rename(columns={"ai_publications": "baseline_avg_2015_2017"})
)
recent_sector_df = (
    state_sector_year_df.loc[state_sector_year_df["Year"].between(2021, 2023)]
    .groupby(["state_std", "Sector"], as_index=False)["ai_publications"]
    .mean()
    .rename(columns={"ai_publications": "recent_avg_2021_2023"})
)
sector_growth_df = baseline_sector_df.merge(recent_sector_df, on=["state_std", "Sector"], how="outer").fillna(0)
sector_growth_df["recent_growth_rate_pct"] = np.where(
    sector_growth_df["baseline_avg_2015_2017"] > 0,
    (sector_growth_df["recent_avg_2021_2023"] / sector_growth_df["baseline_avg_2015_2017"] - 1) * 100,
    np.nan,
)
sector_growth_filtered_df = (
    sector_growth_df.loc[(sector_growth_df["baseline_avg_2015_2017"] >= 5) & (sector_growth_df["recent_avg_2021_2023"] >= 5)]
    .copy()
)
sector_growth_filtered_df["state_sector"] = sector_growth_filtered_df["state_std"] + " — " + sector_growth_filtered_df["Sector"]
sector_growth_filtered_df = sector_growth_filtered_df.sort_values("recent_growth_rate_pct")

fig, ax = plt.subplots(figsize=(10, 6.1))
ax.barh(sector_growth_filtered_df["state_sector"], sector_growth_filtered_df["recent_growth_rate_pct"])
ax.axvline(0, linewidth=1)
for i, value in enumerate(sector_growth_filtered_df["recent_growth_rate_pct"]):
    offset = 5 if value >= 0 else -5
    ha = "left" if value >= 0 else "right"
    ax.text(value + offset, i, f"{value:,.0f}%", va="center", ha=ha, fontsize=9)

ax.set_title("Figure 4. Recent AI publication growth by sector and state", loc="left", fontsize=14, pad=12)
ax.set_xlabel("Growth from 2015-2017 average to 2021-2023 average")
ax.set_ylabel("")
ax.xaxis.set_major_formatter(FuncFormatter(pct_format))
clean_axes(ax)
fig.tight_layout()
plt.show()

display(sector_growth_filtered_df[["state_std", "Sector", "baseline_avg_2015_2017", "recent_avg_2021_2023", "recent_growth_rate_pct"]]
        .sort_values("recent_growth_rate_pct", ascending=False))

# %% Cell 11
# Figure 5. Washington company concentration in 2023 AI publications.
wa_2023_company_df = (
    state_analysis_df.loc[
        (state_analysis_df["state_std"] == "Washington")
        & (state_analysis_df["Category"] == "AI publications")
        & (state_analysis_df["Year"] == 2023)
    ]
    .groupby(["Name", "Sector"], as_index=False)["Value"]
    .sum()
    .rename(columns={"Value": "ai_publications"})
    .sort_values("ai_publications", ascending=False)
)

wa_total_2023 = wa_2023_company_df["ai_publications"].sum()
wa_top2_df = wa_2023_company_df.head(2).copy()
wa_other_value = wa_total_2023 - wa_top2_df["ai_publications"].sum()
wa_concentration_df = pd.concat([
    wa_top2_df[["Name", "ai_publications"]],
    pd.DataFrame({"Name": ["All other Washington companies"], "ai_publications": [wa_other_value]}),
], ignore_index=True)
wa_concentration_df["share_of_washington_2023"] = wa_concentration_df["ai_publications"] / wa_total_2023 * 100
wa_concentration_df = wa_concentration_df.sort_values("ai_publications")

fig, ax = plt.subplots(figsize=(9.5, 4.5))
ax.barh(wa_concentration_df["Name"], wa_concentration_df["ai_publications"])
for i, row in enumerate(wa_concentration_df.itertuples(index=False)):
    ax.text(row.ai_publications + 15, i, f"{row.ai_publications:,.0f} ({row.share_of_washington_2023:.1f}%)", va="center", fontsize=9)

ax.set_title("Figure 5. Washington's 2023 AI publication activity is concentrated in two anchor companies", loc="left", fontsize=14, pad=12)
ax.set_xlabel("AI publications in 2023")
ax.set_ylabel("")
ax.xaxis.set_major_formatter(FuncFormatter(comma_format))
clean_axes(ax)
fig.tight_layout()
plt.show()

display(wa_2023_company_df.head(10))

# %% Cell 12
# Figure 6. R&D-normalized 2023 AI publication output by state.
publication_2023_df = state_publications_df.loc[state_publications_df["Year"] == 2023, ["state_std", "annual_state_metric_total"]].rename(columns={"annual_state_metric_total": "ai_publications_2023"})
rd_publication_df = publication_2023_df.merge(state_rd_df, on="state_std", how="left", validate="one_to_one")
rd_publication_df["ai_publications_per_rd_billion"] = rd_publication_df["ai_publications_2023"] / rd_publication_df["all_business_rd_billions_usd"]
rd_publication_df = rd_publication_df.sort_values("ai_publications_per_rd_billion")

fig, ax = plt.subplots(figsize=(9.5, 4.7))
ax.barh(rd_publication_df["state_std"], rd_publication_df["ai_publications_per_rd_billion"])
for i, row in enumerate(rd_publication_df.itertuples(index=False)):
    ax.text(row.ai_publications_per_rd_billion + 0.5, i, f"{row.ai_publications_per_rd_billion:,.1f}", va="center", fontsize=9)

ax.set_title("Figure 6. 2023 AI publications per $1B of business R&D", loc="left", fontsize=14, pad=12)
ax.set_xlabel("AI publications per $1B of 2023 all-business R&D")
ax.set_ylabel("")
clean_axes(ax)
fig.tight_layout()
plt.show()

display(rd_publication_df[["state_std", "ai_publications_2023", "all_business_rd_millions_usd", "ai_publications_per_rd_billion"]]
        .sort_values("ai_publications_per_rd_billion", ascending=False))
