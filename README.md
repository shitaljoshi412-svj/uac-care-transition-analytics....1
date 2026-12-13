# Care Transition Efficiency & Placement Outcome Analytics

Process-efficiency analysis of the HHS Unaccompanied Children (UAC) Program, using daily reports from 12 Jan 2023 to 21 Dec 2025 (720 reporting days).

Instead of monitoring headcounts only, this project models the program as a pipeline (CBP custody → HHS care → sponsor placement) and measures how efficiently children move through it.

## Contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `uac_analytics.py` | Data cleaning, KPI calculations, bottleneck and stability detection (shared by the dashboard and the paper) |
| `requirements.txt` | Python dependencies |
| `HHS_Unaccompanied_Alien_Children_Program.csv` | Source dataset |
| `UAC_Research_Paper.docx` | Research paper (EDA, insights, recommendations) |
| `UAC_Executive_Summary.docx` | Two-page summary for government stakeholders |

## Run the dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

Keep the CSV in the same folder as `app.py`, or upload it from the sidebar.

## KPIs

| KPI | Definition |
|---|---|
| Transfer Efficiency Ratio | Transfers ÷ children in CBP custody |
| Discharge Effectiveness Index | Discharges ÷ children in HHS care |
| Pipeline Throughput | HHS discharges ÷ CBP apprehensions (>1 means the system is draining) |
| Backlog Accumulation Rate | Mean daily (inflow − exit) per stage |
| Outcome Stability Score | 100 × (1 − coefficient of variation of discharges, rolling 30 readings) |

## Dashboard features

- Pipeline flow visualization (stocks, flows, cumulative volumes)
- Transfer and discharge efficiency panels, plus implied length of stay
- Bottleneck detection: backlog charts, stagnation periods, sustained imbalance
- Outcome trends: monthly changes, stability score, sudden drops, weekday pattern
- Date range selection, ratio/count toggle, adjustable alert thresholds

## Key findings

- The CBP → HHS transfer is fast and tightly linked to intake (about 1.3 days in CBP custody through 2024).
- Discharge from HHS care is the weak stage. Since Feb 2025, discharge effectiveness fell from about 3.1% to 0.7% of the census per day (0.4% by Dec 2025).
- The implied average stay in HHS care rose from about 32 days to 139 days.
- Two long stagnation periods occurred in 2025 (16 Mar–1 Jul and 16 Jul–21 Dec).

## Data notes and limitations

- Reports cover Sunday–Thursday only; missing days are not imputed.
- Stage flows do not reconcile exactly to the HHS census, so results are indicators, not exact accounting.
- The data are aggregate daily counts and cannot establish causes.

## Author

Shital Joshi | 13 December 2026 | Healthcare & Placement Outcome Analytics
