"""Streamlit dashboard. Run: streamlit run src/dashboard.py"""
import os
import sys

# Ensure project root is in python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from src.data import (
    generate_rgb_dataset,
    generate_lidar_dataset,
    generate_thermal_dataset,
    generate_turnaround_dataset
)
from src.fusion import run_inference

st.set_page_config(page_title="Airport Ramp AI", layout="wide", page_icon="âœˆï¸")


@st.cache_resource
def load_cfg():
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def fresh_snapshot(cfg):
    """Simulate a new 1-second sensor snapshot."""
    rgb, _, _ = generate_rgb_dataset(1, cfg["rgb"]["img_size"],
                                      cfg["rgb"]["num_classes"], seed=np.random.randint(1e6))
    lidar, _ = generate_lidar_dataset(1, cfg["lidar"]["n_points"],
                                       cfg["lidar"]["num_classes"], seed=np.random.randint(1e6))
    thermal, _ = generate_thermal_dataset(1, cfg["apu"]["img_size"], seed=np.random.randint(1e6))
    seq, static, _ = generate_turnaround_dataset(1,
                    cfg["turnaround"]["seq_len"], cfg["turnaround"]["n_milestones"],
                    cfg["turnaround"]["n_static"], seed=np.random.randint(1e6))
    return {"rgb": rgb[0], "lidar": lidar[0],
            "thermal": thermal[0], "seq": seq[0], "static": static[0]}


def main():
    cfg = load_cfg()
    st.title("âœˆï¸ Airport Ramp AI  -  Live Operations Dashboard")
    st.caption("Multi-modal perception Â· APU compliance Â· Delay prediction Â· Incident risk")

    if "history" not in st.session_state:
        st.session_state.history = []

    snap = fresh_snapshot(cfg)
    result = run_inference(cfg, snap)
    st.session_state.history.append(result)
    st.session_state.history = st.session_state.history[-50:]

    # ---- Top KPI row ----
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ramp Status", result["ramp"]["status"],
              delta=f"risk {result['ramp']['score']}")
    c2.metric("APU Violation",
              "YES" if result["apu"]["violation"] else "No",
              delta=f"conf {result['apu']['confidence']:.2f}")
    c3.metric("Collision Alerts", len(result["collisions"]))
    c4.metric("Expected Delay",
              f"{result['delay']['expected_delay_min']} min",
              delta=result["delay"]["risk"])

    tabs = st.tabs(["ðŸ›¬ Ramp Overview", "ðŸŒ¡ï¸ APU Compliance",
                    "â±ï¸ Delay Predictions", "âš ï¸ Incident Risk",
                    "ðŸ“Š Cost / Resource"])

    # ---- Tab 1: Ramp overview ----
    with tabs[0]:
        lidar = snap["lidar"]
        from src.models import PointNetSeg
        import torch
        _, _, _, _ = None, None, None, None
        # color by ground truth clusters as visual proxy
        labels = (lidar[:, 2] > 2.0).astype(int)
        fig = px.scatter_3d(x=lidar[:, 0], y=lidar[:, 1], z=lidar[:, 2],
                            color=labels.astype(str),
                            color_discrete_map={"0": "#888", "1": "#E63946"},
                            labels={"color": "cluster"})
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                          scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)",
                                     zaxis_title="Z (m)"))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe({"RGB presence": [result["rgb_presence"] ]},
                     use_container_width=True)

    # ---- Tab 2: APU compliance ----
    with tabs[1]:
        st.subheader("Thermal APU classification")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(snap["thermal"], caption="Thermal frame", clamp=True)
        with col2:
            st.write(f"**APU probability (ON):** {result['apu']['confidence']:.3f}")
            st.write(f"**Violation:** {'ðŸš¨ YES' if result['apu']['violation'] else 'âœ… No'}")
            st.write(f"**Severity:** {result['apu'].get('severity', 'N/A')}")
            st.write("APU usage is banned for noise & emissions compliance. "
                     "Violations are logged for airline penalty workflow.")

    # ---- Tab 3: Delay predictions ----
    with tabs[2]:
        st.subheader("Turnaround TOBT forecast")
        st.write(f"**Expected TOBT offset:** {result['delay']['expected_delay_min']} min")
        st.write(f"**Risk level:** {result['delay']['risk']}")
        hist = [h["delay"]["expected_delay_min"] for h in st.session_state.history]
        if hist:
            st.line_chart({"expected_delay_min": hist})

    # ---- Tab 4: Incident risk ----
    with tabs[3]:
        st.subheader("Collision / proximity alerts")
        if result["collisions"]:
            st.dataframe(result["collisions"], use_container_width=True)
        else:
            st.success("No proximity conflicts detected.")
        st.write(f"**Ramp status:** {result['ramp']['status']}  "
                 f"(score {result['ramp']['score']})")

    # ---- Tab 5: Cost / Resource ----
    with tabs[4]:
        st.subheader("Resource utilisation (rolling window)")
        # Simple rolling cost model
        total = len(st.session_state.history)
        if total:
            apu_viol = sum(h["apu"]["violation"] for h in st.session_state.history)
            coll_inc = sum(len(h["collisions"]) for h in st.session_state.history)
            delay_hi = sum(h["delay"]["risk"] == "HIGH" for h in st.session_state.history)
            df = {"category": ["APU violations", "Collision alerts", "Delay (HIGH)"],
                  "count": [apu_viol, coll_inc, delay_hi]}
            fig = go.Figure([go.Bar(x=df["category"], y=df["count"],
                                    marker_color=["#E63946", "#F4A261", "#2A9D8F"])])
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Rolling window: last {total} snapshots")

    if st.button("ðŸ”„ Refresh snapshot"):
        st.rerun()


if __name__ == "__main__":
    main()
