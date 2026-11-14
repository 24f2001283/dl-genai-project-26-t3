"""SurfaceGuard AI, Streamlit version: segments four defect types on a 128x800 steel-surface image.

Same pipeline as the final Kaggle submission (SUB-007): U-Net ResNet-34 + U-Net EfficientNet-B3
ensemble, four-view flip TTA, per-class threshold / minimum area / presence gate tuned on the holdout.
Weights and settings are pulled once from the W&B artifacts (needs WANDB_API_KEY in the app secrets).
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import streamlit as st
import torch
import wandb

ENTITY = "24f2001283-indian-institute-of-technology-madras"
PROJECT = "24f2001283-t32026"
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": (230, 57, 70), "defect_b": (255, 183, 3), "defect_c": (33, 158, 188), "defect_d": (106, 176, 76)}
H, W = 128, 800
VIEWS = [None, [-1], [-2], [-2, -1]]          # identity, horizontal, vertical, both (dims of [B, 1, H, W])
torch.set_num_threads(2)

st.set_page_config(page_title="SurfaceGuard AI", layout="wide")

try:                                           # key from Streamlit secrets or the environment
    if "WANDB_API_KEY" in st.secrets:
        os.environ["WANDB_API_KEY"] = st.secrets["WANDB_API_KEY"]
except Exception:
    pass


def fetch(name):
    """Download a W&B artifact once; later calls reuse the files already in weights/."""
    root = Path(f"weights/{name}")
    if root.exists() and any(root.iterdir()):
        return root
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is not set. Add it in the app secrets so the model files can be downloaded.")
    art = wandb.Api().artifact(f"{ENTITY}/{PROJECT}/{name}:latest")
    return Path(art.download(root=str(root)))


def load_model(encoder, ckpt):
    m = smp.Unet(encoder_name=encoder, encoder_weights=None, in_channels=1, classes=len(CLASSES),
                 activation=None, aux_params={"classes": len(CLASSES), "dropout": 0.2})
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return m.eval()


@st.cache_resource(show_spinner="Downloading and loading the models (first start only)...")
def load_all():
    models = [load_model("efficientnet-b3", fetch("unet-effb3-cls") / "best.pt"),
              load_model("resnet34", fetch("unet-r34-cls") / "best.pt")]
    params = (pd.read_csv(fetch("ensemble-r34-effb3-tta4-params") / "ensemble_params.csv")
              .set_index("class").loc[CLASSES])
    return models, params


def rle_encode(mask):
    """1-based, column-major run-length encoding, as in the competition."""
    padded = np.concatenate([[0], mask.flatten(order="F"), [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(map(str, runs))


def postprocess(prob_q, cls_p, tau, min_area, cls_t):
    if cls_p < cls_t:                                              # presence gate: whole mask off
        return np.zeros((H, W), dtype=np.uint8)
    b = (prob_q >= int(np.ceil(tau * 255))).astype(np.uint8)       # threshold on 0-255 probabilities
    if min_area > 0 and b.any():                                   # drop regions smaller than min_area
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        small = np.where(stats[:, cv2.CC_STAT_AREA] < min_area)[0]
        b[np.isin(lab, small[small > 0])] = 0
    return b


@torch.no_grad()
def predict(img, models, params):
    x = img.astype(np.float32) / 255.0
    x = (x - x.mean()) / max(float(x.std()), 0.05)                 # per-image z-score, as in training
    x = torch.from_numpy(x)[None, None]                            # [1, 1, 128, 800]

    seg_sum, cls_sum = 0, 0
    for model in models:
        p_sum, c_sum = 0, 0
        for dims in VIEWS:
            xv = torch.flip(x, dims=dims) if dims else x
            s, c = model(xv)                                       # s: [1, 4, 128, 800] logits, c: [1, 4]
            s = s.sigmoid()
            p_sum = p_sum + (torch.flip(s, dims=dims) if dims else s)   # undo the flip before averaging
            c_sum = c_sum + c.sigmoid()
        seg_sum = seg_sum + (p_sum / len(VIEWS) * 255).round().to(torch.int32)
        cls_sum = cls_sum + c_sum / len(VIEWS)
    n = len(models)
    seg_q = ((seg_sum + n // 2) // n).to(torch.uint8)[0].numpy()  # [4, 128, 800]
    cls = (cls_sum / n)[0].numpy()                                 # [4]

    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32)
    rows, rles = [], {}
    for k, c in enumerate(CLASSES):
        p = params.loc[c]
        mask = postprocess(seg_q[k], cls[k], p["tau"], int(p["min_area"]), p["cls_t"])
        if mask.any():
            overlay[mask == 1] = 0.55 * overlay[mask == 1] + 0.45 * np.array(COLORS[c], dtype=np.float32)
        rows.append({"defect type": c, "presence probability": round(float(cls[k]), 3),
                     "mask pixels": int(mask.sum()), "prediction": "defect" if mask.any() else "empty"})
        rles[c] = rle_encode(mask)
    return overlay.clip(0, 255).astype(np.uint8), pd.DataFrame(rows), rles


st.title("SurfaceGuard AI: steel surface defect segmentation")
st.write("Upload a 128×800 grayscale steel-surface image. The model marks up to four defect types and leaves "
         "the image clean when nothing is found. Other image sizes are resized to 128×800.")
st.markdown(" · ".join(f"<span style='color:rgb{COLORS[c]}'>■</span> {c}" for c in CLASSES), unsafe_allow_html=True)

try:
    MODELS, PARAMS = load_all()
except Exception as e:
    st.error(f"The models could not be loaded: {e}")
    st.stop()

up = st.file_uploader("Input image", type=["jpg", "jpeg", "png", "bmp"])
if up is not None:
    raw = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        st.error("This file could not be read as an image.")
        st.stop()
    if raw.shape != (H, W):
        st.info(f"Input was {raw.shape[1]}x{raw.shape[0]}; resized to {W}x{H}, the size the models were trained on.")
        raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
    with st.spinner("Segmenting (two models, four views each)..."):
        overlay, table, rles = predict(raw, MODELS, PARAMS)
    c1, c2 = st.columns(2)
    c1.image(raw, caption="Input", use_container_width=True)
    c2.image(overlay, caption="Predicted defects", use_container_width=True)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.text_area("Run-length encoding (competition format)",
                 "\n".join(f"{c}: {r if r else '(empty)'}" for c, r in rles.items()), height=120)

st.caption("Model: ensemble of U-Net ResNet-34 and U-Net EfficientNet-B3 with a presence classifier, four-view "
           "flip TTA and per-class post-processing. Public leaderboard score 0.69708. "
           "Hiruthik Sudhakar, 24f2001283, IITM BS Data Science, Deep Learning & GenAI Project T3-2026.")
