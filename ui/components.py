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
    """Large card describing the current signal."""
    cls = "buy" if sig.signal_type == BUY else "sell" if sig.signal_type == SELL else ""
    icon = "▲" if sig.signal_type == BUY else "▼" if sig.signal_type == SELL else "■"
    conf_tone = {"Strong": "good", "Medium": "warn"}.get(sig.confidence_label, "neutral")
    if sig.is_trade:
        conf_html = (f'Confidence <span class="badge {conf_tone}">{sig.confidence:.0f}% '
                     f'{sig.confidence_label}</span>')
    else:
        side = "buy" if sum(sig.buy_rules.values()) >= sum(sig.sell_rules.values()) \
            else "sell"
        rules = sig.buy_rules if side == "buy" else sig.sell_rules
        conf_html = (f'<span class="badge neutral">Setup not valid · {side.upper()} side '
                     f'{sum(rules.values())}/{len(rules)} rules</span>')
    levels = ""
    if sig.is_trade:
        levels = (
            '<div class="levels">'
            f'<div><span>Entry</span><b>{fmt_price(sig.entry)}</b></div>'
            f'<div><span>Stop</span><b>{fmt_price(sig.stop)}</b></div>'
            f'<div><span>Take profit</span><b>{fmt_price(sig.target)}</b></div>'
            f'<div><span>Risk : Reward</span><b>1 : {sig.risk_reward:.2f}</b></div>'
            '</div>'
        )
    st.markdown(
        f'<div class="signal-card {cls}">'
        f'<div class="title">{icon} {html.escape(sig.signal_type)}</div>'
        f'<div class="meta">Bar closed {sig.timestamp:%Y-%m-%d %H:%M} UTC · '
        f'{html.escape(sig.timeframe)} · {html.escape(source)} · '
        f'{conf_html}</div>'
        f'{levels}'
        f'<p style="margin-top:14px">{html.escape(sig.reasoning)}</p>'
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
