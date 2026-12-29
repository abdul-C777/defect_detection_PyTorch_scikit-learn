"""Train on defect-free parts only, then evaluate on the untouched test set."""
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from core import AutoEncoder, load, inspect, score, DEVICE

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/metal_nut")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--noise", type=float, default=0.1)
a = p.parse_args()

random.seed(42); torch.manual_seed(42)
good = sorted(Path(a.data, "train/good").glob("*.png"))
if len(good) < 5:
    raise SystemExit(f"No training images found in {a.data}/train/good")
random.shuffle(good)
n_val = max(1, len(good) // 5)
val = [load(f) for f in good[:n_val]]
train = torch.stack([load(f) for f in good[n_val:]])

model = AutoEncoder().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(a.epochs):
    total = 0
    for clean in DataLoader(train, batch_size=16, shuffle=True):
        clean = clean.to(DEVICE)
        noisy = (clean + a.noise * torch.randn_like(clean)).clamp(0, 1)
        loss = torch.nn.functional.mse_loss(model(noisy), clean)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(clean)
    print(f"epoch {epoch+1}/{a.epochs}  loss {total/len(train):.5f}")
model.eval()

# Baseline: difference from the average good part (no neural network)
mean_img = train.mean(0)
def baseline(x):
    return score(((x - mean_img) ** 2).mean(0))

# Threshold comes from held-out GOOD parts, never from test data
thr = float(np.percentile([inspect(model, x)[2] for x in val], 95))
base_thr = float(np.percentile([baseline(x) for x in val], 95))

rows = []
for f in sorted(Path(a.data, "test").glob("*/*.png")):
    x = load(f)
    rows.append({"file": str(f), "type": f.parent.name,
                 "defect": int(f.parent.name != "good"),
                 "score": inspect(model, x)[2], "baseline": baseline(x)})
df = pd.DataFrame(rows)

def metrics(col, t):
    pred = df[col] > t
    return {"AUROC": roc_auc_score(df.defect, df[col]),
            "precision": precision_score(df.defect, pred, zero_division=0),
            "recall": recall_score(df.defect, pred)}

result = {"autoencoder": metrics("score", thr), "baseline": metrics("baseline", base_thr)}
print(pd.DataFrame(result).T.round(3))
Path("results").mkdir(exist_ok=True)
torch.save(model.state_dict(), "results/model.pt")
df.to_csv("results/scores.csv", index=False)
Path("results/metrics.json").write_text(json.dumps({"threshold": thr, **result}, indent=2))
