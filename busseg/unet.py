"""U-Net (ResNet-34 encoder): training and ensemble prediction."""
import random
import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from .data import LesionDataset, letterbox, read_gray, to_tensor, unletterbox


def build_unet(weights="imagenet"):
    return smp.Unet("resnet34", encoder_weights=weights, in_channels=3, classes=1)


def augmentation():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-12, 12), p=0.7),
        A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
        A.RandomGamma((75, 130), p=0.5),
    ])


def _seed_worker(_):
    # Albumentations keeps its own generator; without this, all workers and epochs repeat the same transforms.
    torch.utils.data.get_worker_info().dataset.augment.set_random_seed(torch.initial_seed() % 2**32)


def seg_loss(logits, y):
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return dice.mean() + torch.nn.functional.binary_cross_entropy_with_logits(logits, y)


@torch.no_grad()
def val_dice(model, loader, device):
    model.eval()
    scores = []
    for x, y in loader:
        p = (torch.sigmoid(model(x.to(device))) > 0.5).float().cpu()
        scores += ((2 * (p * y).sum((1, 2, 3)) + 1e-6) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1e-6)).tolist()
    return float(np.mean(scores))


def train_unet(df, seed, path, size=320, epochs=40, batch=16, lr=3e-4, weights="imagenet", workers=2, device="cuda"):
    """Train one member; keep the epoch with the best validation Dice. Returns the history."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr = LesionDataset(df[df.split == "train"], size, augmentation())
    va = LesionDataset(df[df.split == "val"], size)
    tr.augment.set_random_seed(seed)
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=device == "cuda")
    tl = DataLoader(tr, shuffle=True, drop_last=len(tr) > batch, worker_init_fn=_seed_worker, **kw)
    vl = DataLoader(va, **kw)
    model = build_unet(weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=max(0.1, 2 / steps))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    best, history = -1.0, []
    for ep in range(epochs):
        model.train()
        losses = []
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=amp):
                out = model(x)
            loss = seg_loss(out.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        d = val_dice(model, vl, device)
        history.append({"seed": seed, "epoch": ep + 1, "loss": float(np.mean(losses)), "val_dice": d})
        if d > best:
            best = d
            torch.save(model.state_dict(), path)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"seed {seed} | epoch {ep+1:3d}/{epochs} | loss {np.mean(losses):.3f} | val Dice {d:.3f} | best {best:.3f}")
    return history


def load_ensemble(paths, device="cuda"):
    models = []
    for p in paths:
        m = build_unet(None)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        models.append(m.to(device).eval())
    return models


@torch.no_grad()
def predict_members(models, img, size, device="cuda"):
    """Probability map of every member at the ORIGINAL image size: (members, H, W)."""
    x = to_tensor(letterbox(img, size, cv2.INTER_AREA))[None].to(device)
    return np.stack([unletterbox(torch.sigmoid(m(x))[0, 0].float().cpu().numpy(), img.shape) for m in models])
