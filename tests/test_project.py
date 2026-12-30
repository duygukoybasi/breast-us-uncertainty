import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from busseg import data, metrics, sam
from synthetic import make_all


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_all(tmp_path_factory.mktemp("d"))


def test_index_and_patient_split(root):
    df = data.index_busbra(root / "busbra")
    assert len(df) == 54 and df.patient.nunique() == 36
    s = data.split_by_patient(df)
    assert s.groupby("patient").split.nunique().max() == 1
    assert set(s.split) == {"train", "val", "test"}


def test_busbra_without_csv_keeps_views_together(root, tmp_path):
    import shutil
    shutil.copytree(root / "busbra", tmp_path / "b")
    next((tmp_path / "b").rglob("bus_data.csv")).unlink()
    assert data.index_busbra(tmp_path / "b").patient.nunique() == 36


def test_breast_skips_images_without_lesion(root):
    assert len(data.index_breast(root / "breast")) == 9


def test_busi_masks_merge_and_duplicates_go(root):
    df = data.index_busi(root / "busi")
    assert len(df) == 20
    r = df[df.image_id == "benign (2)"].iloc[0]
    assert len(r.masks) == 2
    assert data.read_mask(r.masks, data.read_gray(r.image).shape)[5, 5]
    clean, info = data.deduplicate(df[df.label != "normal"])
    assert info == {"before": 14, "after": 11, "removed": 3, "removed_label_conflict": 2}
    assert not {"benign (7)", "benign (8)", "malignant (1)"} & set(clean.image_id)


@pytest.mark.parametrize("shape", [(100, 200), (200, 100), (333, 500), (64, 64)])
def test_letterbox_round_trip(shape):
    m = np.zeros(shape, np.uint8); m[shape[0]//4:shape[0]//2, shape[1]//3:shape[1]//2] = 1
    back = data.unletterbox(data.letterbox(m, 320, cv2.INTER_NEAREST).astype(np.float32), shape) > .5
    assert back.shape == shape and metrics.dice(back, m > 0) > .95


def test_metrics_known_values():
    a = np.zeros((10, 10), bool); b = a.copy(); a[:4, :5] = 1; b[2:6, :5] = 1
    assert metrics.dice(a, b) == .5 and abs(metrics.iou(a, b) - 1/3) < 1e-9
    assert metrics.hd95(a, a) == 0 and np.isnan(metrics.hd95(a, a & False))
    assert metrics.dice(a & False, b) == 0
    m = np.stack([a, a, a]).astype(float)
    assert metrics.disagreement(m) == 0 and metrics.disagreement(m * 0) == 1


def test_ece_is_small_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(0); p = rng.uniform(.02, 1, 200_000)
    good, bad = metrics.Reliability(), metrics.Reliability()
    good.add(p, rng.random(p.size) < p); bad.add(p, rng.random(p.size) < p ** 3)
    assert good.ece() < .01 < .1 < bad.ece()


def test_bootstrap_widens_with_clustered_patients():
    v = np.repeat([0, 1, 0, 1, 1, 0], 20).astype(float)
    m, lo, hi = metrics.bootstrap_ci(v, np.repeat(range(6), 20))
    _, lo2, hi2 = metrics.bootstrap_ci(v, range(120))
    assert m == .5 and hi - lo > 2 * (hi2 - lo2)


def test_risk_coverage_orders_by_uncertainty():
    c, s = metrics.risk_coverage([.9, .1, .5], [0, 1, .5])
    assert np.allclose(s, [1, .75, .5]) and c[-1] == 1


def test_boxes():
    m = np.zeros((50, 60), bool); m[10:20, 5:25] = 1; m[30:36, 40:50] = 1; m[45, 55] = 1
    assert sam.mask_to_boxes(m).tolist() == [[5, 10, 25, 20], [40, 30, 50, 36]]
    assert sam.mask_to_boxes(m & False).shape == (0, 4)


def test_all_true_lesions_get_a_box_and_filter_drops_specks():
    m = np.zeros((100, 100), bool); m[10:50, 10:50] = 1; m[80:85, 80:85] = 1
    assert len(sam.mask_to_boxes(m)) == 1 and len(sam.mask_to_boxes(m, 0, None)) == 2
    assert sam.keep_main_components(m).sum() == 1600


def test_missed_lesions_are_reported():
    r = metrics.Reliability(); g = np.zeros((9, 9), bool); g[:3] = 1
    r.add(np.full((9, 9), .005), g)
    assert r.ece() == 0 and r.missed() == 1


def test_augmentation_differs_between_workers_and_epochs(root):
    from torch.utils.data import DataLoader
    from busseg import unet
    df = data.index_busbra(root / "busbra").iloc[[0] * 8]
    ds = data.LesionDataset(df, 64, unet.augmentation())
    dl = DataLoader(ds, batch_size=4, num_workers=2, worker_init_fn=unet._seed_worker)
    seen = {x.numpy().tobytes() for _ in range(3) for b, _ in dl for x in b}
    assert len(seen) >= 20


class BoxEcho:
    """Stand-in for SamModel that fills the prompted box: checks the coordinate round trip."""
    def to(self, d): return self
    def eval(self): return self
    def get_image_embeddings(self, x):
        assert x.shape == (1, 3, 1024, 1024); return x
    def __call__(self, image_embeddings, input_boxes, multimask_output):
        import torch, types
        n = input_boxes.shape[1]; out = torch.full((1, n, 1, 256, 256), -9.)
        for i, b in enumerate(input_boxes[0] / 4):
            x0, y0, x1, y1 = b.round().int().tolist(); out[0, i, 0, y0:y1, x0:x1] = 9.
        return types.SimpleNamespace(pred_masks=out)


@pytest.mark.parametrize("style", ["sam", "medsam"])
@pytest.mark.parametrize("shape", [(300, 500), (500, 300)])
def test_sam_coordinates_round_trip(style, shape):
    gt = np.zeros(shape, bool); gt[60:140, 100:220] = 1; gt[200:260, 30:90] = 1
    img = np.random.default_rng(0).integers(0, 255, shape).astype(np.uint8)
    auto, empty = sam.BoxSegmenter(BoxEcho(), style, "cpu")(img, [sam.mask_to_boxes(gt), sam.mask_to_boxes(gt & False)])
    assert metrics.dice(auto, gt) > .97 and not empty.any()


def test_recropped_copy_is_a_duplicate_but_another_scan_is_not():
    from synthetic import sample
    rng = np.random.default_rng(5); a, _ = sample(rng, 300, 400); b, _ = sample(rng, 300, 400)
    s = lambda x: cv2.GaussianBlur(cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32)
    crop = a[12:285, 14:390]
    assert data.aligned_correlation(s(a), s(crop)) > .9
    assert data.aligned_correlation(s(a), s(b)) < .8


def test_margin_grows_the_box():
    gt = np.zeros((512, 512), bool); gt[200:300, 200:300] = 1; img = np.ones((512, 512), np.uint8)
    p, = sam.BoxSegmenter(BoxEcho(), "sam", "cpu", margin=20)(img, [sam.mask_to_boxes(gt)])
    assert p[195, 195] and not p[185, 185]
