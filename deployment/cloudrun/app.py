"""SurfaceGuard AI web app (Google Cloud Run): segments four steel-surface defect types on a 128 x 800 image.

Same pipeline as my final Kaggle submission (SUB-008, public leaderboard 0.71107): U-Nets with EfficientNet-B3,
EfficientNet-B4 and ConvNeXt-small encoders, each with a presence head, four-view flip TTA, and per-class
threshold / minimum area / presence gate. The weights and settings are copied into the container from my W&B
artifacts (unet-effb3-cls, exp-b4-30ep, exp-convnext-30ep, ensemble-final-params), so no key is needed at runtime.
"""
import os
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": (230, 57, 70), "defect_b": (255, 183, 3), "defect_c": (33, 158, 188), "defect_d": (106, 176, 76)}
H, W = 128, 800
VIEWS = [None, [-1], [-2], [-2, -1]]          # identity, left-right, top-bottom, both (dims of [B, 1, H, W])
WEIGHTS = Path(__file__).parent / "weights"
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))


def load_model(encoder, folder):
    m = smp.Unet(encoder_name=encoder, encoder_weights=None, in_channels=1, classes=len(CLASSES),
                 activation=None, aux_params={"classes": len(CLASSES), "dropout": 0.2})
    m.load_state_dict(torch.load(WEIGHTS / folder / "best.pt", map_location="cpu", weights_only=True))
    return m.eval()


MODELS = [load_model("efficientnet-b3", "unet-effb3-cls"),
          load_model("efficientnet-b4", "exp-b4-30ep"),
          load_model("tu-convnext_small", "exp-convnext-30ep")]
PARAMS = pd.read_csv(WEIGHTS / "ensemble-final-params" / "ensemble_params.csv").set_index("class").loc[CLASSES]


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
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        small = np.where(st[:, cv2.CC_STAT_AREA] < min_area)[0]
        b[np.isin(lab, small[small > 0])] = 0
    return b


@torch.no_grad()
def predict(image):
    if image is None:
        raise gr.Error("Upload a grayscale steel-surface image first.")
    t0 = time.time()
    img = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    note = ""
    if img.shape != (H, W):
        note = f"The input was {img.shape[1]} x {img.shape[0]}; it was resized to {W} x {H}, the size the models were trained on."
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

    x = img.astype(np.float32) / 255.0
    x = (x - x.mean()) / max(float(x.std()), 0.05)                 # per-image z-score, as in training
    x = torch.from_numpy(x)[None, None]                            # [1, 1, 128, 800]

    seg_sum, cls_sum = 0, 0
    for model in MODELS:
        p_sum, c_sum = 0, 0
        for dims in VIEWS:
            xv = torch.flip(x, dims=dims) if dims else x
            s, c = model(xv)                                       # s: [1, 4, 128, 800] logits, c: [1, 4]
            s = s.sigmoid()
            p_sum = p_sum + (torch.flip(s, dims=dims) if dims else s)   # undo the flip before averaging
            c_sum = c_sum + c.sigmoid()
        seg_sum = seg_sum + (p_sum / len(VIEWS) * 255).round().to(torch.int32)
        cls_sum = cls_sum + c_sum / len(VIEWS)
    n = len(MODELS)
    seg_q = ((seg_sum + n // 2) // n).to(torch.uint8)[0].numpy()  # [4, 128, 800]
    cls = (cls_sum / n)[0].numpy()                                 # [4]

    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32)
    rows, rles = [], {}
    for k, c in enumerate(CLASSES):
        p = PARAMS.loc[c]
        mask = postprocess(seg_q[k], cls[k], float(p["tau"]), int(p["min_area"]), float(p["cls_t"]))
        if mask.any():
            overlay[mask == 1] = 0.55 * overlay[mask == 1] + 0.45 * np.array(COLORS[c], dtype=np.float32)
        rows.append({"defect type": c, "presence probability": round(float(cls[k]), 3),
                     "mask pixels": int(mask.sum()), "prediction": "defect" if mask.any() else "empty"})
        rles[c] = rle_encode(mask)
    rle_text = "\n".join(f"{c}: {r if r else '(empty)'}" for c, r in rles.items())
    note = (note + " " if note else "") + f"Inference took {time.time() - t0:.1f} s on CPU (3 models x 4 views)."
    return overlay.clip(0, 255).astype(np.uint8), pd.DataFrame(rows), rle_text, note


legend = " &nbsp; ".join(f"<span style='color:rgb{COLORS[c]}'>&#9632;</span> {c}" for c in CLASSES)

with gr.Blocks(title="SurfaceGuard AI") as demo:
    gr.Markdown(
        "# SurfaceGuard AI: steel surface defect segmentation\n"
        "Upload a 128 x 800 grayscale steel-surface image. The model marks up to four defect types and leaves "
        f"the image clean when nothing is found.<br>{legend}")
    inp = gr.Image(type="numpy", image_mode="L", label="Input image")
    btn = gr.Button("Segment", variant="primary")
    out_img = gr.Image(type="numpy", label="Predicted defects")
    with gr.Row():
        out_tab = gr.Dataframe(label="Per defect type")
        out_rle = gr.Textbox(label="Run-length encoding (competition format)", lines=5)
    out_note = gr.Markdown()
    btn.click(predict, inputs=inp, outputs=[out_img, out_tab, out_rle, out_note])
    gr.Markdown(
        "**Model:** average of three U-Nets (EfficientNet-B3, EfficientNet-B4 and ConvNeXt-small encoders, "
        "each with a presence classifier), four-view flip test-time augmentation and per-class post-processing. "
        "Kaggle public leaderboard 0.71107 (SUB-008).<br>"
        "Hiruthik Sudhakar (24f2001283), IIT Madras BS Data Science, Introduction to DL & GenAI Project, T3 2026.")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "8080")))
