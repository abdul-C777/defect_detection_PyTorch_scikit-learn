import json, os
import pandas as pd
import streamlit as st
import torch
from core import AutoEncoder, load, inspect, DEVICE

st.set_page_config(page_title="Part Inspection", layout="wide")
st.title("Visual Defect Inspection")

@st.cache_resource
def get_model():
    m = AutoEncoder().to(DEVICE)
    m.load_state_dict(torch.load("results/model.pt", map_location=DEVICE, weights_only=True))
    return m.eval()

df = pd.read_csv("results/scores.csv")
meta = json.load(open("results/metrics.json"))
top = float(max(df.score.max(), meta["threshold"]) * 1.1)
thr = st.sidebar.slider("Fail threshold", 0.0, top, float(meta["threshold"]), top / 500, format="%.5f")
df["fail"] = df.score > thr

missed = int(((df.defect == 1) & ~df.fail).sum())
false_alarm = int(((df.defect == 0) & df.fail).sum())
c = st.columns(4)
c[0].metric("Parts inspected", len(df))
c[1].metric("Failed", int(df.fail.sum()))
c[2].metric("Missed defects", missed)
c[3].metric("False alarms", false_alarm)

st.subheader("Model vs. baseline (at the validation threshold)")
st.dataframe(pd.DataFrame({k: meta[k] for k in ("autoencoder", "baseline")}).T.round(3))

st.subheader("Share of parts failed, by type")
by_type = df.groupby("type").fail.mean()
st.bar_chart(by_type)

st.subheader("Inspect one part")
file = st.selectbox("Image", df.file)
x = load(file)
recon, err, s = inspect(get_model(), x)
heat = (err / max(thr * 2, 1e-8)).clamp(0, 1)
overlay = x.clone()
overlay[0] = torch.maximum(x[0], heat)
overlay[1:] = x[1:] * (1 - heat)
for col, img, name in zip(st.columns(3), (x, recon, overlay), ("Input", "Reconstruction", "Anomaly map")):
    col.image(img.permute(1, 2, 0).numpy(), caption=name, width="stretch")
st.write(f"**{'FAIL' if s > thr else 'PASS'}** (score {s:.5f})")

# Optional LLM report: only summary numbers are sent, no images
if os.getenv("ANTHROPIC_API_KEY") and st.button("Draft shift report"):
    import anthropic
    stats = {"parts": len(df), "failed": int(df.fail.sum()), "missed": missed,
             "false_alarms": false_alarm, "fail_rate_by_type": by_type.round(2).to_dict()}
    msg = anthropic.Anthropic().messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-6"), max_tokens=1000,
        messages=[{"role": "user", "content":
            "Write a short inspection report for a process engineer. Use only these "
            f"figures and do not guess root causes. This is a labelled test set: {json.dumps(stats)}"}])
    st.write("".join(b.text for b in msg.content if b.type == "text"))
