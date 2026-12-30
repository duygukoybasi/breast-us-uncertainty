"""Find, clean, split and load the three breast-ultrasound datasets."""
from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

COLUMNS = ["dataset", "image_id", "patient", "label", "image", "masks"]


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def read_mask(paths, shape):
    """Union of all mask files of one image, as a boolean array of the image's shape."""
    out = np.zeros(shape, bool)
    for p in paths:
        m = read_gray(p)
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        if m.max() > 0:
            out |= m > m.max() / 2
    return out


def index_busbra(root):
    """BUS-BRA: Images/bus_XXXX-y.png + Masks/mask_XXXX-y.png + bus_data.csv."""
    root = Path(root)
    masks = {p.stem[len("mask_"):]: p for p in root.rglob("mask_*.png")}
    meta = {}
    csvs = list(root.rglob("bus_data.csv"))
    if csvs:
        t = pd.read_csv(csvs[0])
        t.columns = [c.strip().lower() for c in t.columns]
        if {"id", "case"} <= set(t.columns):
            for r in t.to_dict("records"):
                key = re.sub(r"^bus_", "", Path(str(r["id"])).stem)
                meta[key] = (str(r["case"]), str(r.get("pathology", "unknown")).lower())
    rows = []
    for p in sorted(root.rglob("bus_*.png")):
        key = p.stem[len("bus_"):]
        if key not in masks:
            continue
        # Fallback: the number before the dash is the case, so both views stay together.
        case, label = meta.get(key, (re.match(r"\d+", key).group(), "unknown"))
        rows.append(("BUS-BRA", key, f"busbra_{case}", label, str(p), [str(masks[key])]))
    return pd.DataFrame(rows, columns=COLUMNS)


def index_breast(root):
    """BrEaST: caseNNN.png + caseNNN_tumor.png (+ caseNNN_otherK.png for extra lesions)."""
    rows = []
    for p in sorted(Path(root).rglob("case*.png")):
        if not re.fullmatch(r"case\d+", p.stem):
            continue
        masks = sorted(p.parent.glob(f"{p.stem}_tumor*.png")) + sorted(p.parent.glob(f"{p.stem}_other*.png"))
        if any("_tumor" in m.stem for m in masks):
            rows.append(("BrEaST", p.stem, f"breast_{p.stem}", "unknown", str(p), [str(m) for m in masks]))
    return pd.DataFrame(rows, columns=COLUMNS)


def index_busi(root):
    """BUSI: {benign,malignant,normal}/<class> (N).png + _mask.png, _mask_1.png ..."""
    rows = []
    for p in sorted(Path(root).rglob("*.png")):
        m = re.fullmatch(r"(benign|malignant|normal) \((\d+)\)", p.stem)
        if not m:
            continue
        masks = sorted(q for q in p.parent.glob("*.png") if q.stem.startswith(p.stem + "_mask"))
        if masks:
            # BUSI publishes no patient IDs, so every image counts as its own unit.
            rows.append(("BUSI", p.stem, f"busi_{p.stem}", m.group(1), str(p), [str(q) for q in masks]))
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("image_id").reset_index(drop=True)


def _thumb(path, size=32):
    t = cv2.resize(read_gray(path), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def similar_pairs(paths_a, paths_b=None, threshold=0.985):
    """Index pairs whose 32x32 thumbnails correlate above `threshold`."""
    a = np.stack([_thumb(p) for p in paths_a])
    same = paths_b is None
    b = a if same else np.stack([_thumb(p) for p in paths_b])
    i, j = np.where(a @ b.T >= threshold)
    return [(int(x), int(y)) for x, y in zip(i, j) if not same or x < y]


def _small(path, size=128):
    return cv2.GaussianBlur(cv2.resize(read_gray(path), (size, size), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32)


def aligned_correlation(a, b):
    """Correlation of two small images after an affine alignment (robust to re-cropping and rescaling)."""
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE, crit, None, 1)
    except cv2.error:  # did not converge: the images do not match
        return 0.0
    # A huge distortion can "match" anything; a re-exported copy only needs a mild one.
    scale = np.linalg.svd(warp[:, :2], compute_uv=False)
    return float(cc) if 0.75 < scale.min() and scale.max() < 1.33 and np.abs(warp[:, 2]).max() < 40 else 0.0


def scored_pairs(paths, candidate=0.85):
    """{(i, j): aligned correlation} for all pairs that look roughly alike."""
    small = [_small(p) for p in paths]
    return {(i, j): aligned_correlation(small[i], small[j]) for i, j in similar_pairs(paths, threshold=candidate)}


def deduplicate(df, threshold=0.96, scores=None):
    """Keep one image per group of near-duplicates; drop groups whose labels disagree."""
    df = df.reset_index(drop=True)
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    scores = scored_pairs(df.image.tolist()) if scores is None else scores
    pairs = {p for p, s in scores.items() if s >= threshold} | set(similar_pairs(df.image.tolist()))
    for i, j in pairs:
        parent[find(j)] = find(i)
    groups = pd.Series([find(i) for i in range(len(df))])
    keep = []
    n_conflict = 0
    for _, idx in groups.groupby(groups).groups.items():
        if df.label[list(idx)].nunique() > 1:
            n_conflict += len(idx)
        else:
            keep.append(min(idx))
    info = {"before": len(df), "after": len(keep), "removed": len(df) - len(keep),
            "removed_label_conflict": n_conflict}
    return df.loc[sorted(keep)].reset_index(drop=True), info


def split_by_patient(df, val=0.15, test=0.15, seed=42):
    """Random split over patients, never over images."""
    patients = np.array(sorted(df.patient.unique()))
    np.random.default_rng(seed).shuffle(patients)
    n_test, n_val = max(1, round(len(patients) * test)), max(1, round(len(patients) * val))
    where = {p: "test" for p in patients[:n_test]}
    where.update({p: "val" for p in patients[n_test:n_test + n_val]})
    out = df.copy()
    out["split"] = [where.get(p, "train") for p in out.patient]
    sets = [set(out.patient[out.split == s]) for s in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "patient leakage"
    return out


def letterbox(img, size, interpolation):
    """Resize the long side to `size` and pad bottom/right with zeros."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.zeros((size, size), img.dtype)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=interpolation)
    return out


def unletterbox(prob, shape):
    """Undo `letterbox` on a probability map, back to the original image shape."""
    size = prob.shape[0]
    h, w = shape
    s = size / max(h, w)
    crop = prob[:max(1, round(h * s)), :max(1, round(w * s))]
    return cv2.resize(crop.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def to_tensor(img):
    """uint8 gray image -> 3-channel tensor with ImageNet normalisation."""
    x = torch.from_numpy(np.array(img, copy=True)).float().div(255).expand(3, -1, -1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std


class LesionDataset(Dataset):
    """Images are read once, letterboxed and held in memory."""

    def __init__(self, df, size, augment=None):
        self.augment = augment
        self.items = []
        for image, masks in zip(df.image, df.masks):
            img = read_gray(image)
            mask = read_mask(masks, img.shape).astype(np.uint8)
            self.items.append((letterbox(img, size, cv2.INTER_AREA), letterbox(mask, size, cv2.INTER_NEAREST)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, mask = self.items[i]
        if self.augment is not None:
            out = self.augment(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        return to_tensor(img), torch.from_numpy(np.array(mask, copy=True)).float()[None]
