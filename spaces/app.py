"""Streamlit / Hugging Face Space app for exploring held-out Mirage OOF belief trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="CS2 Hidden Enemy Belief Explorer", layout="wide")


@st.cache_data
def load_assets():
    root = Path(__file__).resolve().parent.parent
    demo_dir = root / "docs" / "demo"
    if not demo_dir.exists():
        demo_dir = Path(__file__).resolve().parent / "demo"
    data = json.loads((demo_dir / "sample_rounds.json").read_text(encoding="utf-8"))
    radar = np.asarray(Image.open(demo_dir / "de_mirage.png"))
    return data, radar


data, radar = load_assets()
cells = np.asarray(data["cells"], dtype=np.float32)

st.title("CS2 Hidden Enemy Belief Explorer (Mirage · 30 Matches OOF)")
st.caption("Zero-leakage legal observations (90° FOV + BVH ray occlusion + smoke spheres + flash checks) · Pre-registered Gate.md PASS")

round_ids = [r["id"] for r in data["rounds"]]
col_ctrl1, col_ctrl2 = st.columns([2, 1])
with col_ctrl1:
    r_idx = st.selectbox("Held-out OOF Round", range(len(round_ids)), format_func=lambda i: round_ids[i])
with col_ctrl2:
    model_choice = st.selectbox(
        "Predictor",
        [("gru_p", "BeliefGRU (3-Seed OOF, Calibrated)"), ("prior_p", "Empirical Side x Time Prior"), ("diff_p", "Navmesh Diffusion")],
        format_func=lambda x: x[1],
    )[0]

frames = data["rounds"][r_idx]["frames"]
f_idx = st.slider("Frame Timeline", 0, len(frames) - 1, 0, format="Frame %d")
fr = frames[f_idx]

left, right = st.columns([1.3, 1.0])
with left:
    fig, ax = plt.subplots(figsize=(6.8, 6.8))
    ax.imshow(radar)
    p = np.asarray(fr[model_choice])
    ax.scatter(cells[:, 0], cells[:, 1], c=p, cmap="inferno", s=95, vmin=0.0, vmax=0.14, alpha=0.68)
    if fr["smokes"]:
        sm = np.asarray(fr["smokes"])
        ax.scatter(sm[:, 0], sm[:, 1], s=420, facecolors="lightgray", edgecolors="white", alpha=0.45, label="Smokes")
    if fr["allies"]:
        al = np.asarray(fr["allies"])
        ax.scatter(al[:, 0], al[:, 1], c="cyan", marker="^", s=90, edgecolors="black", label="Allies")
    if fr["vis_enemies"]:
        ve = np.asarray(fr["vis_enemies"])
        ax.scatter(ve[:, 0], ve[:, 1], c="red", marker="o", s=90, edgecolors="white", label="Visible enemies")
    if fr["unseen_enemies"]:
        ue = np.asarray(fr["unseen_enemies"])
        ax.scatter(ue[:, 0], ue[:, 1], c="#39ff14", marker="x", s=110, linewidths=2.5, label="True unseen enemies")
    ax.set_xlim(90, 960)
    ax.set_ylim(890, 130)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    m1, m2, m3 = st.columns(3)
    m1.metric("Clock", f"{fr['t']:.1f}s")
    m2.metric("Unseen K", str(fr["k"]))
    m3.metric("Bomb", fr["bomb_status"])

    m4, m5, m6 = st.columns(3)
    m4.metric("BeliefGRU NLL ↓", f"{fr['gru_nll']:.2f}" if fr["gru_nll"] is not None else "—")
    m5.metric("EmpPrior NLL ↓", f"{fr['prior_nll']:.2f}" if fr["prior_nll"] is not None else "—")
    m6.metric("Diffusion NLL ↓", f"{fr['diff_nll']:.2f}" if fr["diff_nll"] is not None else "—")

    ts = [x["t"] for x in frames]
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.0))
    ax2.plot(ts, [x["prior_nll"] for x in frames], label="EmpPrior", color="#94a3b8")
    ax2.plot(ts, [x["diff_nll"] for x in frames], label="Diffusion", color="#f59e0b")
    ax2.plot(ts, [x["gru_nll"] for x in frames], label="BeliefGRU", color="#10b981", linewidth=2)
    ax2.axvline(fr["t"], color="white", linestyle="--", alpha=0.6)
    ax2.set_xlabel("Round Elapsed Seconds")
    ax2.set_ylabel("Unseen-Enemy NLL")
    ax2.legend()
    ax2.grid(alpha=0.2)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)
