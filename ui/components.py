"""Reusable HTML/Streamlit UI components."""

from __future__ import annotations

import html
from typing import Dict, Optional

import streamlit as st

from quant.signals import BUY, SELL, Signal


def kpi(label: str, value: str, sub: str = "", badge: Optional[str] = None) -> None:
    """Render a KPI card. ``badge`` is one of good/bad/warn/neutral."""
    val_html = (f'<span class="badge {badge}">{html.escape(value)}</span>' if badge
                else html.escape(value))
    st.markdown(
        f'<div class="kpi"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{val_html}</div>'
        f'<div class="sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def tone_for(value: str) -> str:
    """Map a status word to a badge tone."""
    v = value.lower()
    if any(w in v for w in ("bull", "buy", "strong", "win")):
        return "good"
    if any(w in v for w in ("bear", "sell", "loss", "high")):
        return "bad"
    if any(w in v for w in ("moderate", "medium", "developing", "london", "new york",
                            "overlap")):
        return "warn"
    return "neutral"


def fmt_price(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:,.2f}"


def money(x: Optional[float]) -> str:
    """Format a dollar amount with the sign before the $ (e.g. -$143.00)."""
    if x is None:
        return "—"
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def signal_card(sig: Signal, source: str) -> None:
    """Render the decision-first trade verdict with levels and quality checks."""
    cls = "buy" if sig.signal_type == BUY else "sell" if sig.signal_type == SELL else ""
    status = "VALID" if sig.is_trade else "NO TRADE"
    status_tone = "good" if sig.is_trade else "neutral"
    grade_tone = {"A+": "good", "A": "good", "B": "warn"}.get(sig.setup_grade, "neutral")
    trend = html.escape(sig.bias.upper())
    regime = html.escape(sig.regime)
    if sig.is_trade:
        zone = sig.entry_zone or (sig.entry or sig.price, sig.entry or sig.price)
        details = (
            '<div class="levels">'
            f'<div><span>Entry zone</span><b>{zone[0]:,.2f} - {zone[1]:,.2f}</b></div>'
            f'<div><span>Stop loss</span><b>{fmt_price(sig.stop)}</b></div>'
            f'<div><span>Take profit</span><b>{fmt_price(sig.target)}</b></div>'
            f'<div><span>Risk : Reward</span><b>1 : {sig.risk_reward:.2f}</b></div>'
            '</div>'
        )
        reason = sig.reasoning
    else:
        details = (
            '<div class="levels">'
            f'<div><span>Current confidence</span><b>{sig.confidence:.0f}%</b></div>'
            f'<div><span>Minimum required</span><b>{sig.minimum_confidence:.0f}%</b></div>'
            f'<div><span>Setup grade</span><b>{html.escape(sig.setup_grade)}</b></div>'
            f'<div><span>Spread</span><b>{fmt_price(sig.spread)}</b></div>'
            '</div>'
        )
        reason = sig.reasoning or "Market conditions are not good enough. Wait."
    checklist = "".join(
        f'<div class="rule"><span class="{"ok" if passed else "no"}">'
        f'{"✓" if passed else "✗"}</span>{html.escape(name)}</div>'
        for name, passed in sig.checklist.items()
    )
    st.markdown(
        f'<div class="signal-card {cls}">'
        f'<div class="title">XAUUSD TRADE SIGNAL · '
        f'<span class="badge {status_tone}">{status}</span></div>'
        f'<div class="meta">Current trend: {trend} · Market regime: {regime} · '
        f'{html.escape(sig.timeframe)} · {html.escape(source)}</div>'
        f'{details}'
        f'<p style="margin:12px 0 4px"><b>Confidence</b> {sig.confidence:.0f}% · '
        f'<b>Setup grade</b> <span class="badge {grade_tone}">'
        f'{html.escape(sig.setup_grade)}</span></p>'
        f'<p style="margin:8px 0"><b>Reason</b> {html.escape(reason)}</p>'
        f'<div class="signal-checklist">{checklist}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def rule_checklist(title: str, rules: Dict[str, bool], labels: Dict[str, str]) -> None:
    """Render a ✓/✗ checklist of rules."""
    rows = "".join(
        f'<div class="rule"><span class="{"ok" if ok else "no"}">'
        f'{"✓" if ok else "✗"}</span>{html.escape(labels[k])}</div>'
        for k, ok in rules.items()
    )
    passed = sum(rules.values())
    st.markdown(f"**{title}** · {passed}/{len(rules)} passed")
    st.markdown(f'<div class="kpi">{rows}</div>', unsafe_allow_html=True)


def demo_banner() -> None:
    st.markdown(
        '<div class="demo-banner">⚠ DEMO MODE — synthetic prices, not real market data. '
        "Turn it off in Settings before using any signal.</div>",
        unsafe_allow_html=True,
    )
