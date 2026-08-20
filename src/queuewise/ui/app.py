"""Streamlit demo: weekly staffing plan + what-if simulator."""

from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.environ.get("QUEUEWISE_API_URL", "http://localhost:8190")

st.set_page_config(page_title="queuewise", page_icon="☎️", layout="wide")
st.title("☎️ queuewise")
st.caption("Arrival forecasting, Erlang-C staffing, and discrete-event validation with abandonment")


def _ok() -> bool:
    try:
        return httpx.get(f"{API_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


if not _ok():
    st.error(f"API not reachable at {API_URL}. Start it with `make api`.")
    st.stop()

tab_plan, tab_whatif = st.tabs(["Next-week staffing plan", "What-if simulator"])

with tab_plan:
    r = httpx.get(f"{API_URL}/forecast-week", timeout=300)
    if r.status_code != 200:
        st.warning(r.json().get("detail", r.text))
    else:
        body = r.json()
        df = pd.DataFrame(body["hours"])
        c1, c2 = st.columns(2)
        c1.metric("Peak concurrent agents", body["peak_agents"])
        c2.metric("Total agent-hours / week", f"{body['agent_hours']:,}")
        pivot = df.pivot(index="hour_of_day", columns="day_of_week", values="scheduled_agents")
        fig = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                y=pivot.index,
                colorscale="Blues",
            )
        )
        fig.update_layout(height=440, yaxis_title="Hour of day")
        st.plotly_chart(fig, use_container_width=True)

with tab_whatif:
    col1, col2 = st.columns(2)
    rate = col1.slider("Arrivals per hour", 5, 400, 120)
    agents = col2.slider("Agents on the floor", 1, 80, 16)
    r = httpx.get(f"{API_URL}/staff", params={"rate": rate}, timeout=120)
    if r.status_code == 200:
        rec = r.json()
        st.caption(
            f"Erlang-C recommends **{rec['productive_agents']} productive** "
            f"({rec['scheduled_agents']} scheduled at 30% shrinkage) for the 80/30 target."
        )
    if st.button("Simulate this staffing", type="primary"):
        rs = httpx.post(
            f"{API_URL}/simulate",
            json={"arrival_rate_per_hour": rate, "n_agents": agents},
            timeout=120,
        )
        if rs.status_code != 200:
            st.error(rs.json().get("detail", rs.text))
        else:
            sim = rs.json()
            c1, c2, c3 = st.columns(3)
            c1.metric("Service level (sim)", f"{sim['mean_service_level']:.0%}")
            c2.metric("Abandon rate", f"{sim['mean_abandon_rate']:.1%}")
            c3.metric("Worst replication", f"{sim['worst_service_level']:.0%}")
            if sim["mean_abandon_rate"] > 0.05:
                st.warning("Abandonment above 5% — Erlang-C flatters this configuration.")
