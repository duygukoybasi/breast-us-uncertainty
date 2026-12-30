# Breast ultrasound segmentation: does a foundation model beat a small U-Net, and does the model know when it is wrong?

[Türkçe özet](#türkçe-özet)

A U-Net ensemble trained on one public dataset is compared with SAM and MedSAM on two datasets it has never seen. The project also measures whether disagreement inside the ensemble warns about bad outlines.

> Research and education only. Not a medical device. Do not use it for diagnosis.

## Results

![Mean Dice of five methods on three datasets](figures/comparison_en.png)

Shaded rows receive the box of the true lesion. They are an upper limit, not a fair rival.

| Fully automatic method, mean Dice (95% CI) | BUS-BRA test | BrEaST (external) | BUSI (external) |
|---|---|---|---|
| U-Net ensemble | **0.909** (0.896–0.922) | **0.763** (0.732–0.790) | 0.702 (0.676–0.729) |
| U-Net box → SAM | 0.876 (0.861–0.890) | 0.743 (0.713–0.769) | 0.667 (0.642–0.694) |
| U-Net box → MedSAM | 0.859 (0.846–0.872) | 0.751 (0.719–0.780) | 0.704 (0.678–0.731) |

1. **The foundation models did not beat the U-Net** when they had to rely on its boxes. MedSAM tied with it on BUSI; its gap on BrEaST is small and borderline (0.012, CI 0.000–0.023).
2. **Performance drops on new datasets**, from 0.91 to 0.76 and 0.70.
3. **Finding the lesion is the bottleneck, not outlining it.** With the true box, MedSAM rises from 0.75 to 0.86 on BrEaST.
4. **Ensemble disagreement is a useful warning.** Referring the 20% most uncertain BrEaST images to a human lifts Dice on the rest from 0.76 to 0.83. It is not a guarantee: 3 of the 34 failures (Dice < 0.5) fell in the more certain half.

![Mean Dice when only the most certain images are kept](figures/uncertainty_en.png)

![Examples at the 5th, 50th and 95th percentile of Dice](figures/examples.png)

Green: expert. Yellow: model. The right image of each pair is the uncertainty map ("belirsizlik"). Examples were picked by Dice percentile, not by hand. Images: BUS-BRA (top) and BrEaST (bottom), CC BY 4.0, with outlines added.

## Limitations

- **The model draws a lesion in 132 of 133 lesion-free BUSI images.** It never saw a normal image in training, so it cannot be used for screening.
- Confidence is too high on new data (pixel calibration error 0.05 on BUS-BRA, 0.18 on BUSI, over pixels with p > 0.01).
- BUSI has no patient IDs. 153 of 647 lesion images were removed as copies or because copies had conflicting labels, but different frames of one patient may remain.
- MedSAM may have seen BUSI during its own training, so BrEaST is its more trustworthy test.
- One architecture, one training dataset, no clinical validation.

## Method in short

| Step | Choice |
|---|---|
| Training data | BUS-BRA, 1,875 images of 1,064 patients, split **by patient** (1,319 / 282 / 274 images) |
| U-Net | ResNet-34 encoder (ImageNet), 320 px, Dice + BCE loss, 40 epochs, 3 seeds |
| Model selection | Best epoch and SAM/MedSAM input settings chosen on BUS-BRA validation images only |
| Uncertainty | 1 − mean pairwise Dice between the three members |
| Intervals | Bootstrap over patients (over images for BUSI and BrEaST) |

Two problems found while checking the first results, and fixed:

- MedSAM looked poor because its input was scaled wrongly. With ImageNet normalisation, a stretched square input and a 20-pixel box margin, its validation Dice rose from 0.77 to 0.88.
- The first duplicate search in BUSI missed re-cropped copies. Pairs are now aligned before they are compared (99 → 153 images removed). The threshold was set by looking at borderline pairs.

UltraSam and MedSAM-3 are left out on purpose: UltraSam's data list includes all three datasets, and the MedSAM-3 work uses BUSI.

## Run it

Open `notebook.ipynb` in Google Colab, choose a T4 GPU and run all cells. It downloads the data, trains, evaluates and draws the figures. Training took about 40 minutes.

```bash
pip install -r requirements.txt
python -m pytest tests      # synthetic data, no download needed
python app.py               # demo; needs checkpoints/unet_seed*.pt from the notebook
```

Training was run twice from scratch and gave identical U-Net scores for every image. Trained weights are not included in the repository.

```
busseg/     data cleaning, U-Net, SAM wrapper, metrics, evaluation
tests/      unit tests and a synthetic dataset generator
tools/      builds notebook.ipynb from the package
results/    per-image scores and summary tables of the reported run
figures/    figures used above
```

## Data

The images are not redistributed here, apart from the examples above. Please cite the datasets if you use them.

- **BUS-BRA**, Gómez-Flores et al. (2024), CC BY 4.0: https://zenodo.org/records/8231412
- **BrEaST-Lesions-USG**, The Cancer Imaging Archive, CC BY 4.0: https://www.cancerimagingarchive.net/collection/breast-lesions-usg/
- **BUSI**, Al-Dhabyani et al. (2020), used through Kaggle: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset

## Türkçe özet

Meme ultrasonunda tümör sınırını çizen bir U-Net topluluğunu, SAM ve MedSAM ile hiç görmediği iki veri setinde karşılaştırdım.

- Temel modeller tam otomatik kullanımda U-Net'i geçemedi (Dice: BUS-BRA 0,91, BrEaST 0,76, BUSI 0,70).
- Asıl zorluk sınırı çizmek değil, lezyonu bulmak: gerçek yer verilince MedSAM BrEaST'te 0,75'ten 0,86'ya çıkıyor.
- Modellerin anlaşmazlığı işe yarayan bir uyarı: en belirsiz %20 uzmana bırakılırsa BrEaST'te Dice 0,76'dan 0,83'e yükseliyor.
- Model, lezyonsuz 133 görüntünün 132'sinde yine de lezyon çizdi. Tarama ya da tanı için kullanılamaz.

## License

Code: MIT. The datasets and the SAM/MedSAM weights keep their own licenses.
