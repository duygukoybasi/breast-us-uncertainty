"""Tiny fake datasets in the same folder layouts as the real ones (for tests only)."""
from pathlib import Path
import cv2
import numpy as np


def sample(rng, h=None, w=None, lesion=True):
    h, w = h or int(rng.integers(110, 160)), w or int(rng.integers(140, 200))
    base = cv2.GaussianBlur(rng.normal(120, 60, (h, w)).astype(np.float32), (0, 0), 2) + rng.normal(0, 14, (h, w))
    base += np.linspace(25, -25, h)[:, None] + cv2.resize(rng.normal(0, 25, (4, 5)).astype(np.float32), (w, h))
    m = np.zeros((h, w), np.uint8)
    if lesion:
        c = (int(rng.integers(w // 3, 2 * w // 3)), int(rng.integers(h // 3, 2 * h // 3)))
        cv2.ellipse(m, c, (int(rng.integers(14, 32)), int(rng.integers(10, 22))), float(rng.integers(-25, 25)), 0, 360, 255, -1)
        base -= cv2.GaussianBlur(m, (0, 0), 2) / 255 * 75
    return np.clip(base, 0, 255).astype(np.uint8), m


def make_all(root, n=36, seed=0):
    root, rng = Path(root), np.random.default_rng(seed)
    w = lambda p, a: cv2.imwrite(str(p), a)
    bra = root / "busbra" / "BUSBRA"
    (bra / "Images").mkdir(parents=True); (bra / "Masks").mkdir()
    rows = ["ID,Case,Histology,Pathology,BIRADS,Side"]
    for c in range(1, n + 1):
        for side in ("l", "r")[: 1 + c % 2]:
            i, m = sample(rng)
            w(bra / "Images" / f"bus_{c:04d}-{side}.png", i); w(bra / "Masks" / f"mask_{c:04d}-{side}.png", m)
            rows.append(f"bus_{c:04d}-{side},{c},x,{'benign' if c % 3 else 'malignant'},3,{side}")
    (bra / "bus_data.csv").write_text("\n".join(rows))
    br = root / "breast" / "BrEaST"; br.mkdir(parents=True)
    for c in range(1, 11):
        i, m = sample(rng, lesion=c != 10)
        w(br / f"case{c:03d}.png", i)
        if c != 10:
            w(br / f"case{c:03d}_tumor.png", m)
    bu = root / "busi" / "Dataset_BUSI_with_GT"
    for cls in ("benign", "malignant", "normal"):
        (bu / cls).mkdir(parents=True)
        for k in range(1, 7):
            i, m = sample(rng, lesion=cls != "normal")
            w(bu / cls / f"{cls} ({k}).png", i); w(bu / cls / f"{cls} ({k})_mask.png", m)
    # benign 7 repeats benign 1; benign 8 repeats malignant 1 (conflicting label); benign 2 has a 2nd mask
    for src, dst in (("benign/benign (1)", "benign/benign (7)"), ("malignant/malignant (1)", "benign/benign (8)")):
        for s in ("", "_mask"):
            w(bu / f"{dst}{s}.png", cv2.imread(str(bu / f"{src}{s}.png"), 0))
    extra = np.zeros_like(cv2.imread(str(bu / "benign/benign (2)_mask.png"), 0)); extra[2:12, 2:12] = 255
    w(bu / "benign/benign (2)_mask_1.png", extra)
    return root


def tiny_sam():
    from transformers import SamConfig, SamModel
    c = SamConfig(vision_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, mlp_dim=32,
                                     output_channels=256, global_attn_indexes=[0], window_size=14))
    return SamModel(c)
