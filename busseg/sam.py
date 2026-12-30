"""SAM and MedSAM with box prompts (Hugging Face weights, explicit preprocessing)."""
import cv2
import numpy as np
import torch

SIZE = 1024


def mask_to_boxes(mask, min_fraction=0.1, max_boxes=3, min_pixels=10):
    """One xyxy box per connected component; specks below `min_fraction` of the largest are ignored.
    Use min_fraction=0, max_boxes=None to keep every true lesion."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = sorted((stats[i] for i in range(1, n)), key=lambda s: -s[cv2.CC_STAT_AREA])
    if not comps:
        return np.zeros((0, 4), np.float32)
    big = comps[0][cv2.CC_STAT_AREA]
    keep = [s for s in comps if s[cv2.CC_STAT_AREA] >= max(min_fraction * big, min(min_pixels, big))][:max_boxes]
    return np.array([[s[0], s[1], s[0] + s[2], s[1] + s[3]] for s in keep], np.float32)


def keep_main_components(mask, min_fraction=0.1, max_parts=3):
    """The same speck filter as `mask_to_boxes`, applied to the mask itself."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return mask.copy()
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i in np.argsort(-area)[:max_parts] if area[i] >= min_fraction * area.max()]
    return np.isin(lab, keep)


class BoxSegmenter:
    """SamModel wrapper with explicit preprocessing.

    The presets were chosen on BUS-BRA *validation* images only (see the notebook). For these Hugging Face
    weights MedSAM needs ImageNet-normalised input too: with plain [0, 1] input its Dice was about 0.12 lower.
    """

    PRESETS = {"sam": dict(stretch=True, clip=False, norm="imagenet"),
               "medsam": dict(stretch=True, clip=False, norm="imagenet")}  # plus margin=20

    def __init__(self, model, style, device="cuda", margin=0, **options):
        # margin: pixels added around every box, in the model's 1024-pixel frame
        self.model, self.device, self.margin = model.to(device).eval(), device, margin
        self.opt = {**self.PRESETS[style], **options}

    @classmethod
    def from_hub(cls, name, style, device="cuda"):
        from transformers import SamModel
        return cls(SamModel.from_pretrained(name), style, device)

    def _prepare(self, img):
        h, w = img.shape
        if self.opt["stretch"]:
            nh, nw = SIZE, SIZE
        else:
            s = SIZE / max(h, w)
            nh, nw = round(h * s), round(w * s)
        src, interp = img.astype(np.float32), cv2.INTER_LINEAR
        if self.opt["clip"] and (img > 0).any():
            lo, hi = np.percentile(img[img > 0], [0.5, 99.5])
            src = np.where(img > 0, np.clip(src, lo, hi), 0).astype(np.float32)
        if self.opt["norm"] == "unit":
            interp = cv2.INTER_CUBIC
        r = cv2.resize(src, (nw, nh), interpolation=interp)
        x = np.repeat(r[None], 3, 0)
        if self.opt["norm"] == "unit":
            x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
        else:
            mean = np.array([123.675, 116.28, 103.53], np.float32)[:, None, None]
            std = np.array([58.395, 57.12, 57.375], np.float32)[:, None, None]
            x = (x - mean) / std
        canvas = np.zeros((3, SIZE, SIZE), np.float32)
        canvas[:, :nh, :nw] = x
        return torch.from_numpy(canvas)[None].to(self.device), nh, nw

    @torch.no_grad()
    def __call__(self, img, box_sets):
        """Segment one image for several box sets (the image is encoded only once)."""
        h, w = img.shape
        out = [np.zeros((h, w), bool) for _ in box_sets]
        if not any(len(b) for b in box_sets):
            return out
        x, nh, nw = self._prepare(img)
        emb = self.model.get_image_embeddings(x)
        for k, boxes in enumerate(box_sets):
            if not len(boxes):
                continue  # no box -> no prediction; it is scored as a miss
            b = np.asarray(boxes) * [nw / w, nh / h, nw / w, nh / h] + self.margin * np.array([-1, -1, 1, 1])
            b = torch.tensor(np.clip(b, 0, [nw, nh, nw, nh]), dtype=torch.float32)[None]
            low = self.model(image_embeddings=emb, input_boxes=b.to(self.device), multimask_output=False).pred_masks
            low = low.float().reshape(len(boxes), 1, *low.shape[-2:])
            up = torch.nn.functional.interpolate(low, (SIZE, SIZE), mode="bilinear", align_corners=False)
            up = torch.nn.functional.interpolate(up[:, :, :nh, :nw], (h, w), mode="bilinear", align_corners=False)
            out[k] = (up[:, 0] > 0).any(0).cpu().numpy()
        return out
