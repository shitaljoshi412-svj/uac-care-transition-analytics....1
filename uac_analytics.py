"""Shared analytics for the Care Transition Efficiency & Placement Outcome project.

Used by both the Streamlit dashboard (app.py) and the report generator, so every
number in the paper can be reproduced live in the dashboard.
"""
import numpy as np
import pandas as pd

COLS = {
    "Date": "date",
    "Children apprehended and placed in CBP custody*": "apprehended",
    "Children in CBP custody": "cbp_custody",
    "Children transferred out of CBP custody": "transferred",
    "Children in HHS Care": "hhs_care",
    "Children discharged from HHS Care": "discharged",
}
FLOW = ["apprehended", "cbp_custody", "transferred", "hhs_care", "discharged"]


def load_data(path_or_buffer) -> pd.DataFrame:
    """Load + clean the raw HHS UAC CSV."""
    raw = pd.read_csv(path_or_buffer)
    raw = raw.rename(columns=COLS)[list(COLS.values())]
    raw = raw.dropna(how="all")                      # file ships with ~450 blank rows
    raw["date"] = pd.to_datetime(raw["date"], format="%B %d, %Y")
    for c in FLOW:                                   # HHS column uses thousands separators
        raw[c] = pd.to_numeric(raw[c].astype(str).str.replace(",", ""), errors="coerce")
    df = (raw.dropna(subset=["date"]).drop_duplicates("date")
             .sort_values("date").reset_index(drop=True))
    return df


def _safe_div(a, b):
    return a / b.replace(0, np.nan)


def add_metrics(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Add daily + rolling process metrics (all KPIs from the project brief)."""
    d = df.copy()
    # --- Daily ratios -------------------------------------------------------
    d["transfer_ratio"] = _safe_div(d["transferred"], d["cbp_custody"])      # Transfers / CBP custody
    d["discharge_ratio"] = _safe_div(d["discharged"], d["hhs_care"])         # Discharges / HHS care
    # --- Net flows (positive = backlog building) ---------------------------
    d["cbp_net"] = d["apprehended"] - d["transferred"]                        # inflow - exit, CBP stage
    d["hhs_net"] = d["transferred"] - d["discharged"]                         # inflow - exit, HHS stage
    d["hhs_delta"] = d["hhs_care"].diff()                                     # observed change in HHS census
    # --- Rolling (smoothed) versions ---------------------------------------
    r = lambda s: s.rolling(window, min_periods=max(3, window // 2)).sum()
    d["transfer_eff_r"] = _safe_div(r(d["transferred"]), r(d["cbp_custody"]))
    d["discharge_eff_r"] = _safe_div(r(d["discharged"]), r(d["hhs_care"]))
    d["throughput_r"] = _safe_div(r(d["discharged"]), r(d["apprehended"]))    # exits / entries (end to end)
    d["cbp_stage_tp_r"] = _safe_div(r(d["transferred"]), r(d["apprehended"]))
    d["hhs_stage_tp_r"] = _safe_div(r(d["discharged"]), r(d["transferred"]))
    d["cbp_backlog_r"] = d["cbp_net"].rolling(window, min_periods=3).mean()
    d["hhs_backlog_r"] = d["hhs_net"].rolling(window, min_periods=3).mean()
    d["cum_hhs_imbalance"] = d["hhs_net"].cumsum()
    # --- Implied length of stay (Little's law: stock / daily exit rate) -----
    d["cbp_los_days"] = _safe_div(d["cbp_custody"].rolling(window, min_periods=3).mean(),
                                  d["transferred"].rolling(window, min_periods=3).mean())
    d["hhs_los_days"] = _safe_div(d["hhs_care"].rolling(window, min_periods=3).mean(),
                                  d["discharged"].rolling(window, min_periods=3).mean())
    # --- Outcome stability: 1 - CV of discharges over a 30-reading window --
    mean30 = d["discharged"].rolling(30, min_periods=10).mean()
    std30 = d["discharged"].rolling(30, min_periods=10).std()
    d["discharge_cv"] = _safe_div(std30, mean30)
    d["stability_score"] = (100 * (1 - d["discharge_cv"].clip(0, 1))).round(1)
    # Sudden drop: discharges >50% below the *prior* 14-reading mean
    prior = d["discharged"].shift(1).rolling(14, min_periods=7).mean()
    d["sudden_drop"] = (d["discharged"] < 0.5 * prior) & (prior >= 50)
    # --- Calendar -----------------------------------------------------------
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    d["dow"] = d["date"].dt.day_name()
    d["is_weekend_report"] = d["date"].dt.dayofweek >= 5  # Sat/Sun (Sunday is the only one populated)
    return d


def backlog_streaks(d: pd.DataFrame, col: str = "hhs_net", min_len: int = 10) -> pd.DataFrame:
    """Runs of consecutive readings where net flow is positive (stage is filling up)."""
    pos = (d[col] > 0).astype(int)
    grp = (pos != pos.shift()).cumsum()
    rows = []
    for _, g in d.groupby(grp):
        if pos.loc[g.index[0]] == 1 and len(g) >= min_len:
            rows.append(dict(start=g["date"].iloc[0], end=g["date"].iloc[-1], readings=len(g),
                             net_added=g[col].sum()))
    return pd.DataFrame(rows)


def stagnation_periods(d: pd.DataFrame, rate_threshold: float = 0.01, min_len: int = 14) -> pd.DataFrame:
    """Stretches where the 7-day discharge effectiveness stays below a threshold."""
    low = (d["discharge_eff_r"] < rate_threshold).astype(int)
    grp = (low != low.shift()).cumsum()
    rows = []
    for _, g in d.groupby(grp):
        if low.loc[g.index[0]] == 1 and len(g) >= min_len:
            rows.append(dict(start=g["date"].iloc[0], end=g["date"].iloc[-1], readings=len(g),
                             avg_hhs_care=g["hhs_care"].mean()))
    return pd.DataFrame(rows)


def monthly_summary(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("month")
    m = g.agg(readings=("date", "count"), apprehended=("apprehended", "mean"),
              cbp_custody=("cbp_custody", "mean"), transferred=("transferred", "mean"),
              hhs_care=("hhs_care", "mean"), discharged=("discharged", "mean"),
              transferred_sum=("transferred", "sum"), discharged_sum=("discharged", "sum"),
              apprehended_sum=("apprehended", "sum"))
    m["transfer_eff"] = m["transferred"] / m["cbp_custody"]
    m["discharge_eff"] = m["discharged"] / m["hhs_care"]
    m["throughput"] = m["discharged_sum"] / m["apprehended_sum"].replace(0, np.nan)
    m["hhs_net_mean"] = g["hhs_net"].mean()
    m["stability"] = g["stability_score"].mean()
    m["discharge_cv_m"] = g["discharged"].std() / g["discharged"].mean()
    m["mom_discharge_change"] = m["discharged"].pct_change()
    return m.reset_index()


def weekday_summary(d: pd.DataFrame) -> pd.DataFrame:
    order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    w = d.groupby("dow").agg(readings=("date", "count"), transferred=("transferred", "mean"),
                             discharged=("discharged", "mean"), apprehended=("apprehended", "mean"),
                             transfer_eff=("transfer_ratio", "mean"),
                             discharge_eff=("discharge_ratio", "mean"))
    return w.reindex([o for o in order if o in w.index]).reset_index()


def kpi_snapshot(d: pd.DataFrame) -> dict:
    """Headline KPI values for any filtered window."""
    s = lambda c: d[c].sum()
    return dict(
        transfer_eff=s("transferred") / s("cbp_custody") if s("cbp_custody") else np.nan,
        discharge_eff=s("discharged") / s("hhs_care") if s("hhs_care") else np.nan,
        throughput=s("discharged") / s("apprehended") if s("apprehended") else np.nan,
        cbp_stage_tp=s("transferred") / s("apprehended") if s("apprehended") else np.nan,
        hhs_stage_tp=s("discharged") / s("transferred") if s("transferred") else np.nan,
        backlog_rate=d["hhs_net"].mean(),
        cbp_backlog_rate=d["cbp_net"].mean(),
        stability=d["stability_score"].mean(),
        hhs_los=d["hhs_care"].mean() / d["discharged"].mean() if d["discharged"].mean() else np.nan,
        cbp_los=d["cbp_custody"].mean() / d["transferred"].mean() if d["transferred"].mean() else np.nan,
        sudden_drops=int(d["sudden_drop"].sum()),
    )
