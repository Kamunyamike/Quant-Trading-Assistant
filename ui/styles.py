"""Global CSS for a professional, responsive dark UI."""

from __future__ import annotations

import streamlit as st

from ui import theme as t

CSS = f"""
<style>
:root {{
  --bg: {t.BG}; --surface: {t.SURFACE}; --surface2: {t.SURFACE_2}; --border: {t.BORDER};
  --text: {t.TEXT}; --muted: {t.TEXT_MUTED}; --gold: {t.GOLD};
  --good: {t.GOOD}; --bad: {t.BAD}; --warn: {t.WARN}; --neutral: {t.NEUTRAL};
}}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); }}

/* KPI card */
.kpi {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px 16px; height: 100%; min-height: 96px;
}}
.kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase;
  letter-spacing: 0.06em; margin-bottom: 6px; }}
.kpi .value {{ color: var(--text); font-size: 1.45rem; font-weight: 650; line-height: 1.2; }}
.kpi .sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 4px; }}

/* Badges */
.badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px;
  border-radius: 999px; font-weight: 600; font-size: 0.85rem; border: 1px solid; }}
.badge.good {{ color: var(--good); border-color: var(--good); background: rgba(10,172,35,0.10); }}
.badge.bad  {{ color: var(--bad);  border-color: var(--bad);  background: rgba(235,98,99,0.10); }}
.badge.warn {{ color: var(--warn); border-color: var(--warn); background: rgba(251,179,21,0.10); }}
.badge.neutral {{ color: var(--muted); border-color: var(--neutral);
  background: rgba(91,101,119,0.15); }}

/* Signal card */
.signal-card {{ background: var(--surface); border: 1px solid var(--border);
  border-left: 5px solid var(--neutral); border-radius: 12px; padding: 18px 22px; }}
.signal-card.buy  {{ border-left-color: var(--good); }}
.signal-card.sell {{ border-left-color: var(--bad); }}
.signal-card .title {{ font-size: 1.6rem; font-weight: 700; margin-bottom: 4px; }}
.signal-card .meta {{ color: var(--muted); font-size: 0.85rem; }}
.levels {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 10px; margin-top: 14px; }}
.levels div {{ background: var(--surface2); border-radius: 8px; padding: 10px 12px; }}
.levels span {{ display: block; color: var(--muted); font-size: 0.75rem;
  text-transform: uppercase; letter-spacing: 0.05em; }}
.levels b {{ font-size: 1.15rem; }}

/* Rule checklist */
.rule {{ display: flex; gap: 10px; align-items: center; padding: 6px 0;
  border-bottom: 1px dashed var(--border); font-size: 0.92rem; }}
.rule:last-child {{ border-bottom: none; }}
.rule .ok {{ color: var(--good); font-weight: 700; width: 18px; }}
.rule .no {{ color: var(--bad); font-weight: 700; width: 18px; }}

.demo-banner {{ background: rgba(251,179,21,0.12); border: 1px solid var(--warn);
  color: var(--warn); padding: 8px 14px; border-radius: 8px; font-weight: 600;
  margin-bottom: 12px; }}
.muted {{ color: var(--muted); }}
.brand {{ color: var(--gold); font-weight: 700; }}

@media (max-width: 768px) {{
  .kpi .value {{ font-size: 1.2rem; }}
  .signal-card .title {{ font-size: 1.3rem; }}
  .block-container {{ padding-left: 0.8rem; padding-right: 0.8rem; }}
}}
</style>
"""


def inject_css() -> None:
    """Inject the global stylesheet once per page run."""
    st.markdown(CSS, unsafe_allow_html=True)
