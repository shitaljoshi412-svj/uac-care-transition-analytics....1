"""Care Transition Efficiency & Placement Outcome Analytics - Streamlit dashboard.
Run:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from uac_analytics import (add_metrics, backlog_streaks, kpi_snapshot, load_data,
                           monthly_summary, stagnation_periods, weekday_summary)

st.set_page_config(page_title="UAC Care Transition Analytics", page_icon="📊", layout="wide")
BLUE, AMBER, GREEN, RED = "#1d4ed8", "#f59e0b", "#059669", "#dc2626"


@st.cache_data
def get_data(src):
    return load_data(src)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Controls")
upload = st.sidebar.file_uploader("Dataset (CSV)", type="csv")
src = upload if upload else "HHS_Unaccompanied_Alien_Children_Program.csv"
try:
    raw = get_data(src)
except FileNotFoundError:
    st.error("Place HHS_Unaccompanied_Alien_Children_Program.csv next to app.py or upload it in the sidebar.")
    st.stop()

dmin, dmax = raw["date"].min().date(), raw["date"].max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
    st.info("Select both a start and an end date."); st.stop()
window = st.sidebar.slider("Rolling window (readings)", 3, 30, 7)
ratio_mode = st.sidebar.radio("Metric view", ["Ratio (%) - rate based", "Count - volume based"])
use_ratio = ratio_mode.startswith("Ratio")

st.sidebar.markdown("---")
st.sidebar.subheader("Visual alert thresholds")
thr_transfer = st.sidebar.slider("Min transfer efficiency (%/day)", 0, 100, 50) / 100
thr_discharge = st.sidebar.slider("Min discharge effectiveness (%/day)", 0.0, 5.0, 1.0, 0.1) / 100
thr_backlog = st.sidebar.slider("Max HHS backlog (children/day, +ve = filling)", 0, 100, 20)
thr_stab = st.sidebar.slider("Min stability score", 0, 100, 60)

full = add_metrics(raw, window)                       # metrics on full history (rolling windows stay valid)
d = full[(full.date >= pd.Timestamp(rng[0])) & (full.date <= pd.Timestamp(rng[1]))].copy()
if d.empty:
    st.warning("No readings in the selected range."); st.stop()
k = kpi_snapshot(d)

st.title("Care Transition Efficiency & Placement Outcome Analytics")
st.caption(f"HHS Unaccompanied Children Program | {len(d)} reporting days, {rng[0]:%d %b %Y} - {rng[1]:%d %b %Y}")

# ------------------------------------------------------------------ KPI cards + alerts
def card(col, label, value, ok, help_):
    col.metric(label, value, "On track" if ok else "ALERT", delta_color="normal" if ok else "inverse", help=help_)

c = st.columns(5)
card(c[0], "Transfer Efficiency", f"{k['transfer_eff']:.0%}", k["transfer_eff"] >= thr_transfer,
     "Transfers / children in CBP custody (daily, pooled over range).")
card(c[1], "Discharge Effectiveness", f"{k['discharge_eff']:.2%}", k["discharge_eff"] >= thr_discharge,
     "Discharges / children in HHS care (share of census placed per day).")
c[2].metric("Pipeline Throughput", f"{k['throughput']:.2f}x",
            "Draining" if k["throughput"] >= 1 else "Filling", delta_color="normal" if k["throughput"] >= 1 else "inverse",
            help="Total exits (HHS discharges) / total entries (CBP apprehensions). >1 means the system is draining.")
card(c[3], "HHS Backlog Rate", f"{k['backlog_rate']:+.1f}/day", k["backlog_rate"] <= thr_backlog,
     "Mean daily (transfers in - discharges out). Positive = backlog building.")
card(c[4], "Outcome Stability", f"{k['stability']:.0f}/100", k["stability"] >= thr_stab,
     "100 x (1 - coefficient of variation of discharges over 30 readings).")
c2 = st.columns(3)
c2[0].metric("Implied HHS stay", f"{k['hhs_los']:.0f} days", help="Average census / average daily discharges (Little's law).")
c2[1].metric("Implied CBP stay", f"{k['cbp_los']:.1f} days", help="Average CBP custody / average daily transfers.")
c2[2].metric("Sudden discharge drops", k["sudden_drops"], help="Readings >50% below the prior 14-reading mean.")

tabs = st.tabs(["Pipeline Flow", "Transfer & Discharge", "Bottlenecks", "Outcome Trends", "Data & Method"])

# ------------------------------------------------------------------ Tab 1
with tabs[0]:
    st.subheader("Care pipeline: CBP custody -> HHS care -> sponsor placement")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Stocks (children in care)", f"Flows ({window}-reading average)"))
    fig.add_scatter(x=d.date, y=d.hhs_care, name="In HHS care", line=dict(color=BLUE), row=1, col=1)
    fig.add_scatter(x=d.date, y=d.cbp_custody, name="In CBP custody", line=dict(color=AMBER), row=1, col=1)
    for col, nm, colr in [("apprehended", "Apprehended", AMBER), ("transferred", "Transferred to HHS", GREEN),
                          ("discharged", "Discharged to sponsors", BLUE)]:
        fig.add_scatter(x=d.date, y=d[col].rolling(window, min_periods=1).mean(), name=nm, line=dict(color=colr), row=2, col=1)
    fig.update_layout(height=620, legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, use_container_width=True)
    tot = d[["apprehended", "transferred", "discharged"]].sum()
    sankey = go.Figure(go.Sankey(
        node=dict(label=["Apprehended (CBP intake)", "Transferred to HHS", "Discharged to sponsor"],
                  color=[AMBER, GREEN, BLUE], pad=25),
        link=dict(source=[0, 1], target=[1, 2], value=[tot.apprehended, tot.discharged],
                  customdata=[tot.transferred, tot.discharged],
                  hovertemplate="%{value:,.0f} children<extra></extra>")))
    sankey.update_layout(height=260, title="Cumulative volume reported in range (children)")
    st.plotly_chart(sankey, use_container_width=True)
    st.caption(f"Reported totals in range: {tot.apprehended:,.0f} apprehended, {tot.transferred:,.0f} transferred, "
               f"{tot.discharged:,.0f} discharged. Days without a report (mostly Fri/Sat) are not imputed.")

# ------------------------------------------------------------------ Tab 2
with tabs[1]:
    st.subheader("Transfer & discharge efficiency")
    a, b = st.columns(2)
    if use_ratio:
        f1 = go.Figure(go.Scatter(x=d.date, y=d.transfer_eff_r * 100, line=dict(color=GREEN)))
        f1.add_hline(y=thr_transfer * 100, line_dash="dash", line_color=RED, annotation_text="alert threshold")
        f1.update_layout(title="Transfer efficiency (% of CBP custody transferred / day)", height=380)
        f2 = go.Figure(go.Scatter(x=d.date, y=d.discharge_eff_r * 100, line=dict(color=BLUE)))
        f2.add_hline(y=thr_discharge * 100, line_dash="dash", line_color=RED, annotation_text="alert threshold")
        f2.update_layout(title="Discharge effectiveness (% of HHS care discharged / day)", height=380)
    else:
        f1 = go.Figure(); f1.add_scatter(x=d.date, y=d.cbp_custody.rolling(window).mean(), name="In CBP custody", line=dict(color=AMBER))
        f1.add_scatter(x=d.date, y=d.transferred.rolling(window).mean(), name="Transferred", line=dict(color=GREEN))
        f1.update_layout(title="CBP custody vs transfers (children/day)", height=380)
        f2 = go.Figure(); f2.add_scatter(x=d.date, y=d.discharged.rolling(window).mean(), name="Discharged", line=dict(color=BLUE))
        f2.add_scatter(x=d.date, y=d.transferred.rolling(window).mean(), name="Transferred in", line=dict(color=GREEN))
        f2.update_layout(title="HHS inflow vs discharges (children/day)", height=380)
    a.plotly_chart(f1, use_container_width=True); b.plotly_chart(f2, use_container_width=True)
    los = go.Figure()
    los.add_scatter(x=d.date, y=d.hhs_los_days.clip(upper=400), name="Implied HHS stay", line=dict(color=BLUE))
    los.add_scatter(x=d.date, y=d.cbp_los_days.clip(upper=400), name="Implied CBP stay", line=dict(color=AMBER))
    los.update_layout(title="Implied length of stay (days, log scale)", yaxis_type="log", height=360)
    st.plotly_chart(los, use_container_width=True)
    low = d[d.discharge_eff_r < thr_discharge]
    (st.error if len(low) else st.success)(
        f"{len(low)} of {len(d)} readings ({len(low)/len(d):.0%}) fall below the discharge-effectiveness threshold.")

# ------------------------------------------------------------------ Tab 3
with tabs[2]:
    st.subheader("Bottleneck detection")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("HHS backlog (transfers in - discharges out)", "CBP backlog (apprehensions - transfers out)"))
    for r_, col in enumerate(["hhs_backlog_r", "cbp_backlog_r"], start=1):
        fig.add_bar(x=d.date, y=d[col], marker_color=np.where(d[col] > 0, RED, GREEN), row=r_, col=1, showlegend=False)
    fig.add_hline(y=thr_backlog, line_dash="dash", line_color=RED, row=1, col=1)
    fig.update_layout(height=560)
    st.plotly_chart(fig, use_container_width=True)
    cum = go.Figure(go.Scatter(x=d.date, y=d.hhs_net.cumsum(), fill="tozeroy", line=dict(color=RED)))
    cum.update_layout(title="Cumulative HHS imbalance in range (+ = more in than out)", height=300)
    st.plotly_chart(cum, use_container_width=True)
    s1, s2 = st.columns(2)
    s1.markdown("**Sustained stagnation** (discharge effectiveness under threshold, 14+ readings)")
    sp = stagnation_periods(d, thr_discharge)
    s1.dataframe(sp if len(sp) else pd.DataFrame({"result": ["None detected"]}), use_container_width=True)
    s2.markdown("**Sustained HHS backlog growth** (net inflow > 0 for 10+ consecutive readings)")
    bs = backlog_streaks(d, "hhs_net", 10)
    s2.dataframe(bs if len(bs) else pd.DataFrame({"result": ["None detected"]}), use_container_width=True)

# ------------------------------------------------------------------ Tab 4
with tabs[3]:
    st.subheader("Outcome trend analysis")
    m = monthly_summary(d)
    a, b = st.columns(2)
    f = go.Figure(go.Bar(x=m.month, y=m.discharged, marker_color=BLUE))
    f.update_layout(title="Mean daily discharges by month", height=340); a.plotly_chart(f, use_container_width=True)
    f = go.Figure(go.Bar(x=m.month, y=m.mom_discharge_change * 100, marker_color=np.where(m.mom_discharge_change >= 0, GREEN, RED)))
    f.update_layout(title="Month-over-month change in discharges (%)", height=340); b.plotly_chart(f, use_container_width=True)
    stab = go.Figure(go.Scatter(x=d.date, y=d.stability_score, line=dict(color=BLUE), name="Stability"))
    sd = d[d.sudden_drop]
    stab.add_scatter(x=sd.date, y=sd.stability_score, mode="markers", marker=dict(color=RED, size=9), name="Sudden drop")
    stab.add_hline(y=thr_stab, line_dash="dash", line_color=RED)
    stab.update_layout(title="Outcome Stability Score", height=340)
    st.plotly_chart(stab, use_container_width=True)
    w = weekday_summary(d); w = w[w.readings >= 10]
    wk = go.Figure()
    wk.add_bar(x=w.dow, y=w.transferred, name="Transfers", marker_color=GREEN)
    wk.add_bar(x=w.dow, y=w.discharged, name="Discharges", marker_color=BLUE)
    wk.update_layout(barmode="group", title="Weekday pattern (mean per reported day)", height=340)
    st.plotly_chart(wk, use_container_width=True)
    st.caption("Fri/Sat rarely appear in the source file (2 and 0 readings), so the comparison is Sun-Thu only.")
    st.dataframe(m.round(3), use_container_width=True)

# ------------------------------------------------------------------ Tab 5
with tabs[4]:
    st.markdown("""
**KPI definitions** (all computed in `uac_analytics.py`)
| KPI | Formula |
|---|---|
| Transfer Efficiency Ratio | Transfers / Children in CBP custody |
| Discharge Effectiveness Index | Discharges / Children in HHS care |
| Pipeline Throughput | Total exits (HHS discharges) / total entries (CBP apprehensions); >1 = draining |
| Backlog Accumulation Rate | Mean(inflow - outflow) per stage; positive = filling |
| Outcome Stability Score | 100 x (1 - CV of discharges, rolling 30 readings) |

**Caveats.** Reports are Sun-Thu only; missing days are not imputed. HHS census changes also reflect inflows other than CBP
transfers (e.g. ICE and direct referrals) and age-outs, so stage flows do not reconcile exactly to the census.
Implied length of stay is a steady-state approximation.""")
    st.download_button("Download computed metrics (CSV)", d.to_csv(index=False), "uac_metrics.csv", "text/csv")
    st.dataframe(d.tail(50), use_container_width=True)download_button("Download CSV", dg.to_csv().encode(), "uac_metrics.csv")
