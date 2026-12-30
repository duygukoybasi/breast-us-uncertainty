"""Score every method on every test image, at the original image resolution."""
import numpy as np
import pandas as pd
from .data import read_gray, read_mask
from .metrics import Reliability, bootstrap_ci, dice, disagreement, hd95, iou
from .sam import keep_main_components, mask_to_boxes
from .unet import predict_members

# fair = uses only the image. oracle = is told where the lesion is (box from the ground truth).
FAIR, ORACLE = "auto", "oracle"


def evaluate(df, models, segmenters, size, device="cuda", progress=lambda x, **k: x):
    rows, rel = [], Reliability()
    for r in progress(list(df.itertuples()), desc=df.dataset.iloc[0]):
        img = read_gray(r.image)
        gt = read_mask(r.masks, img.shape)
        if not gt.any():
            continue
        members = predict_members(models, img, size, device)
        mean = members.mean(0)
        rel.add(mean, gt)
        pred = mean > 0.5
        out = {("U-Net (single)", FAIR): members[0] > 0.5, ("U-Net ensemble", FAIR): pred,
               ("U-Net ensemble, cleaned", FAIR): keep_main_components(pred)}
        boxes = [mask_to_boxes(pred), mask_to_boxes(gt, min_fraction=0, max_boxes=None)]
        for name, seg in segmenters.items():
            auto, oracle = seg(img, boxes)
            out[(f"U-Net box -> {name}", FAIR)] = auto
            out[(f"True box -> {name}", ORACLE)] = oracle
        unc = disagreement(members)
        for (method, kind), p in out.items():
            rows.append(dict(dataset=r.dataset, image_id=r.image_id, patient=r.patient, label=r.label,
                             method=method, kind=kind, dice=dice(p, gt), iou=iou(p, gt), hd95=hd95(p, gt),
                             empty=not p.any(), uncertainty=unc, lesion_fraction=float(gt.mean())))
    return pd.DataFrame(rows), rel


def summarise(res):
    out = []
    for (ds, m, k), g in res.groupby(["dataset", "method", "kind"], sort=False):
        d, lo, hi = bootstrap_ci(g.dice, g.patient)
        out.append(dict(dataset=ds, method=m, kind=k, images=len(g), patients=g.patient.nunique(), dice=d,
                        ci_low=lo, ci_high=hi, median_dice=g.dice.median(), iou=g.iou.mean(),
                        hd95_pct=g.hd95.mean(), hd95_n=int(g.hd95.notna().sum()), empty_pct=100 * g["empty"].mean(), failures_pct=100 * (g.dice < 0.5).mean()))
    return pd.DataFrame(out)


def paired_difference(res, a, b):
    """Mean Dice(a) - Dice(b) per dataset on the same images, with a patient-level 95% CI."""
    out = []
    for ds, g in res.groupby("dataset", sort=False):
        w = g.pivot(index=["patient", "image_id"], columns="method", values="dice")
        if a in w and b in w:
            d, lo, hi = bootstrap_ci(w[a] - w[b], w.index.get_level_values("patient"))
            out.append(dict(dataset=ds, a=a, b=b, difference=d, ci_low=lo, ci_high=hi,
                            clear=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(out)


def false_alarms(df, models, size, device="cuda", min_fraction=0.001):
    """Share of lesion-free images in which the ensemble still draws a lesion."""
    hits = [(predict_members(models, read_gray(p), size, device).mean(0) > 0.5).mean() > min_fraction for p in df.image]
    return float(np.mean(hits)), len(hits)
