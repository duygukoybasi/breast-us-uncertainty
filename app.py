"""Gradio demo: python app.py  (expects checkpoints/unet_seed*.pt)"""
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
import torch
from busseg.metrics import disagreement, entropy
from busseg.unet import load_ensemble, predict_members

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 320


def make_demo(models, size=SIZE, device=DEVICE):
    def run(img):
        if img is None:
            raise gr.Error("Please upload an ultrasound image.")
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        members = predict_members(models, gray, size, device)
        mean = members.mean(0)
        rgb = np.repeat(gray[..., None], 3, 2).copy()
        cs, _ = cv2.findContours((mean > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = cv2.drawContours(rgb.copy(), cs, -1, (0, 230, 118), max(1, round(max(gray.shape) / 250)))
        e = entropy(mean)
        heat = cv2.cvtColor(cv2.applyColorMap((e * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        a = (0.75 * e)[..., None]
        heat = (rgb * (1 - a) + heat * a).astype(np.uint8)
        text = "No lesion outlined." if not cs else f"Ensemble agreement: {1 - disagreement(members):.2f} (1 = all models draw the same outline)"
        return outline, heat, text

    return gr.Interface(run, gr.Image(type="numpy", label="Breast ultrasound"),
                        [gr.Image(label="Predicted outline"), gr.Image(label="Uncertainty"), gr.Textbox(label="Agreement")],
                        title="Breast ultrasound segmentation with uncertainty",
                        description="Research demo. Not a medical device; not for diagnosis or clinical use.")


if __name__ == "__main__":
    ckpts = sorted(Path("checkpoints").glob("unet_seed*.pt"))
    if not ckpts:
        raise SystemExit("No checkpoints found in ./checkpoints. Run the notebook first.")
    make_demo(load_ensemble(ckpts, DEVICE)).launch()
