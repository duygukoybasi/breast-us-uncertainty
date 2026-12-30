"""Rebuild notebook.ipynb from the modules, so notebook and package never drift apart."""
from pathlib import Path
import nbformat as nbf
R = Path(__file__).parents[1]
C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = []
md = lambda s: cells.append(M(s.strip()))
code = lambda s: cells.append(C(s.strip()))

md("""
# Meme ultrasonunda tümör segmentasyonu: U-Net mi, temel modeller mi?

**Soru:** Büyük temel modeller (SAM, MedSAM), bu iş için eğitilmiş küçük bir U-Net'ten daha mı iyi? Hiç görmedikleri bir hastanenin görüntülerinde ne oluyor? Model ne zaman yanıldığını biliyor mu?

| Aşama | Veri | Ülke |
|---|---|---|
| Eğitim, doğrulama, iç test | BUS-BRA (hasta bazında ayrılır) | Brezilya |
| Dış test 1 | BrEaST | Polonya |
| Dış test 2 | BUSI (tekrarlar ayıklanır) | Mısır |

**Başlamadan önce:** Üst menüden *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU* seç, sonra *Tümünü çalıştır* de. Sekmeyi açık bırak.

> Araştırma ve eğitim amaçlıdır. Tıbbi cihaz değildir, tanı için kullanılamaz.
""")
md("## 1. Kurulum")
code("""
import os, sys, subprocess
SMOKE = os.environ.get("BUS_SMOKE") == "1"   # yalnızca otomatik test için
if not SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "albumentations",
                    "transformers", "kagglehub", "gradio"], check=True)
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Cihaz:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")
assert SMOKE or DEVICE == "cuda", "GPU kapalı! Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU seçip baştan çalıştır."
""")
md("## 2. Proje kodu\nAşağıdaki hücreler `busseg` paketini oluşturur. GitHub reposundaki dosyaların aynısıdır.")
code("from pathlib import Path\nPath('busseg').mkdir(exist_ok=True)")
for f in ["busseg/__init__.py", "busseg/data.py", "busseg/unet.py", "busseg/sam.py", "busseg/metrics.py", "busseg/evaluate.py", "app.py"]:
    code(f"%%writefile {f}\n" + (R / f).read_text())
md("## 3. Ayarlar")
code("""
import json, random, shutil, zipfile, urllib.request
import numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from busseg import data, unet, sam, metrics, evaluate as ev

SIZE   = 320
EPOCHS = 3 if SMOKE else 40
SEEDS  = [0, 1] if SMOKE else [0, 1, 2]     # her tohum ayrı bir model: topluluk (ensemble)
DATA   = Path(os.environ.get("BUS_DATA", "veri"))
# Colab bağlantısı koparsa emek kaybolmasın diye modeller ve sonuçlar Google Drive'ına yazılır (izin penceresi açılır).
KOK = Path(".")
if not SMOKE:
    try:
        from google.colab import drive
        drive.mount("/content/drive"); KOK = Path("/content/drive/MyDrive/meme_us_projesi"); KOK.mkdir(exist_ok=True)
    except Exception as e:
        print("UYARI: Drive bağlanmadı, bağlantı koparsa her şey silinir!", e)
OUT    = KOK / "sonuclar"; (OUT / "sekiller").mkdir(parents=True, exist_ok=True)
CKPT   = KOK / "checkpoints"; CKPT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
def kaydet(ad): plt.savefig(OUT / "sekiller" / f"{ad}.png"); plt.show()
""")
md("""
## 4. Verileri indir
Hücre her veri setini önce Drive'daki `meme_us_projesi` klasöründe arar, yoksa otomatik indirmeyi dener, o da olmazsa senden zip dosyasını ister. En sağlamı ilk ikisini tarayıcıdan indirip o klasöre koymaktır:
- **BUS-BRA:** [Zenodo](https://zenodo.org/records/8231412) → `BUSBRA.zip` (134 MB, CC BY 4.0)
- **BrEaST:** [TCIA](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) → "Images and masks" zip dosyası (CC BY 4.0)
- **BUSI:** Kaggle'dan otomatik iner.
""")
code("""
def indir(url, hedef):
    istek = urllib.request.Request(url, headers={"User-Agent": "bus-segmentation-notebook/1.0 (research)"})
    with urllib.request.urlopen(istek, timeout=120) as r, open(hedef, "wb") as f:
        shutil.copyfileobj(r, f)

def yerlestir(ad, kaynak, indeksle, beklenen):
    # Önce geçici klasöre açar, sayıyı kontrol eder, ancak doğruysa kalıcı yapar.
    gecici = DATA / (ad + "_tmp"); shutil.rmtree(gecici, ignore_errors=True)
    if Path(kaynak).is_dir(): shutil.copytree(kaynak, gecici)
    else:
        with zipfile.ZipFile(kaynak) as f: f.extractall(gecici)
    n = len(indeksle(gecici))
    if n != beklenen:
        shutil.rmtree(gecici); raise RuntimeError(f"{ad}: {n} görüntü bulundu, {beklenen} bekleniyordu. Yanlış ya da eksik dosya; hücreyi yeniden çalıştır.")
    gecici.rename(DATA / ad)

def hazirla(ad, indeksle, beklenen, anahtarlar, otomatik, sayfa):
    # Sıra: zaten hazır mı > Drive klasöründe zip var mı > otomatik indir > elle yükle
    if (DATA / ad).exists(): print(ad, "hazır"); return
    for z in sorted(KOK.glob("*.zip")):
        if any(k in z.name.lower() for k in anahtarlar):
            try: print(ad, "Drive'dan açılıyor:", z.name); return yerlestir(ad, z, indeksle, beklenen)
            except (RuntimeError, zipfile.BadZipFile) as e: print("  bu dosya uymadı:", e)
    try: print(ad, "indiriliyor..."); return yerlestir(ad, otomatik(), indeksle, beklenen)
    except Exception as e: print("  otomatik inmedi:", e)
    print(f"\\n>>> {ad} için zip dosyasını tarayıcından indir: {sayfa}\\n>>> Sonra aşağıdaki düğmeyle seç (ya da Drive'daki meme_us_projesi klasörüne koyup hücreyi yeniden çalıştır).")
    from google.colab import files
    secilen = files.upload()
    if not secilen: raise RuntimeError(f"{ad} zip dosyası seçilmedi. Hücreyi yeniden çalıştır.")
    z = Path(next(iter(secilen))); yerlestir(ad, z, indeksle, beklenen)
    if KOK != Path("."): shutil.copy(z, KOK / f"{anahtarlar[0]}_yedek.zip")   # bir daha sorulmasın

def url_zip(ad, url):
    z = DATA / f"{ad}.zip"; indir(url, z); return z

def kaggle_busi():
    import kagglehub
    return kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset")

DATA.mkdir(exist_ok=True)
if not SMOKE:
    hazirla("busbra", data.index_busbra, 1875, ["busbra", "bus-bra"],
            lambda: url_zip("busbra", "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1"), "https://zenodo.org/records/8231412")
    hazirla("breast", data.index_breast, 252, ["breast-lesions", "breast_lesions"],
            lambda: url_zip("breast", "https://www.cancerimagingarchive.net/wp-content/uploads/BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip"),
            "https://www.cancerimagingarchive.net/collection/breast-lesions-usg/")
    hazirla("busi", data.index_busi, 780, ["busi", "archive"], kaggle_busi,
            "https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset")

busbra, breast, busi_all = data.index_busbra(DATA/"busbra"), data.index_breast(DATA/"breast"), data.index_busi(DATA/"busi")
print(f"BUS-BRA: {len(busbra)} görüntü, {busbra.patient.nunique()} hasta (beklenen 1875 / 1064)")
print(f"BrEaST : {len(breast)} lezyonlu görüntü (beklenen 252)")
print(f"BUSI   : {len(busi_all)} görüntü (beklenen 780):", busi_all.label.value_counts().to_dict())
if not SMOKE:
    assert busbra.patient.nunique() == 1064, "BUS-BRA hasta sayısı tutmuyor"
bos = [r.image_id for d in (busbra, breast, busi_all[busi_all.label != "normal"]) for r in d.itertuples()
       if not data.read_mask(r.masks, data.read_gray(r.image).shape).any()]
print("Boş maske:", bos or "yok")
""")
md("""
## 5. Veri temizliği ve hasta bazında ayırma
1. BUSI'de benzer çiftler önce hizalanır, sonra karşılaştırılır; böylece hafif kırpılmış kopyalar da yakalanır. Her kopya grubundan bir görüntü kalır (ters çevrilmiş kopyalar gözden kaçabilir). Etiketi çelişen gruplar tamamen atılır.
2. Eğitim verisinin bir benzeri dış testlerde varsa o görüntü testten çıkarılır.
3. BUS-BRA **hastaya göre** bölünür: aynı kadının iki görüntüsü asla farklı kümelere düşmez.
""")
code("""
ham = busi_all[busi_all.label != "normal"].reset_index(drop=True)
puan = data.scored_pairs(ham.image.tolist()); ESIK = 0.96
pd.DataFrame([(ham.image_id[i], ham.image_id[j], s) for (i, j), s in puan.items()], columns=["a", "b", "hizali_korelasyon"]).to_csv(OUT / "busi_ciftler.csv", index=False)
busi, bilgi = data.deduplicate(ham, threshold=ESIK, scores=puan)
print("BUSI tekrar temizliği:", bilgi)
capraz, capraz_es = {}, []
def capraz_temizle(df):
    es = data.similar_pairs(df.image.tolist(), busbra.image.tolist())
    capraz[df.dataset.iloc[0]] = len({i for i, _ in es})
    capraz_es.extend((df.image[i], busbra.image[j]) for i, j in es)
    return df.drop(index=sorted({i for i, _ in es})).reset_index(drop=True)
busi, breast = capraz_temizle(busi), capraz_temizle(breast)
print("Eğitim verisine benzediği için çıkarılan:", capraz)

busbra = data.split_by_patient(busbra)
print(busbra.groupby("split").agg(goruntu=("image", "size"), hasta=("patient", "nunique")))
testler = {"BUS-BRA": busbra[busbra.split == "test"], "BrEaST": breast, "BUSI": busi}

fig, ax = plt.subplots(2, 3, figsize=(10, 6))
for k, (ad, df) in enumerate(testler.items()):
    r = df.sample(1, random_state=1).iloc[0]; img = data.read_gray(r.image)
    ax[0, k].imshow(img, cmap="gray"); ax[0, k].set_title(ad)
    ax[1, k].imshow(img, cmap="gray"); ax[1, k].contour(data.read_mask(r.masks, img.shape), [0.5], colors="#00e676", linewidths=1.5)
for a in ax.flat: a.axis("off")
ax[1, 1].set_title("Uzman çizimi (yeşil)"); kaydet("1_veri_ornekleri")
""")
md("""
**Kontrol et:** Yeşil çizgi koyu lezyonun kenarına oturuyor mu? Aşağıda eşiğe **en yakın** çiftler var, yani en zor kararlar. Üsttekiler tekrar sayıldı, gerçekten aynı görüntü olmalılar. Alttakiler tekrar sayılmadı, farklı görüntü olmalılar.
""")
code("""
ham[~ham.image_id.isin(busi.image_id)][["image_id", "label"]].to_csv(OUT / "busi_cikarilan.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 3)); ax.hist(list(puan.values()), 60, color="#1565c0"); ax.axvline(ESIK, color="#c62828", ls="--")
ax.set(xlabel="Hizalanmış korelasyon", ylabel="Çift sayısı", yscale="log", title="Kesikli çizgi: tekrar eşiği"); kaydet("2a_benzerlik_dagilimi")
sirali = sorted(puan, key=puan.get)
kabul, ret = [c for c in sirali if puan[c] >= ESIK][:8], [c for c in sirali if puan[c] < ESIK][::-1][:8]
fig, ax = plt.subplots(4, 8, figsize=(17, 9))
for a in ax.flat: a.axis("off")
for g, (grup, ad) in enumerate(((kabul, "TEKRAR"), (ret, "farklı"))):
    for k, c in enumerate(grup):
        for s in (0, 1):
            a = ax[2*g + k//4, 2*(k%4) + s]; a.imshow(data.read_gray(ham.image[c[s]]), cmap="gray"); a.set_title(f"{ham.image_id[c[s]]} | {ad} {puan[c]:.2f}", fontsize=7)
plt.tight_layout(); kaydet("2_busi_tekrarlari")
if capraz_es:
    n = min(4, len(capraz_es)); fig, ax = plt.subplots(2, n, figsize=(3*n, 5), squeeze=False)
    for k in range(n):
        for s in (0, 1): ax[s, k].imshow(data.read_gray(capraz_es[k][s]), cmap="gray"); ax[s, k].axis("off")
    plt.suptitle("Üst: dış test, alt: eğitim verisindeki benzeri"); kaydet("2b_capraz_benzerler")
""")
md("## 6. U-Net topluluğunu eğit\nAynı ağ farklı rastgele başlangıçlarla eğitilir. En iyi epoch yalnızca doğrulama kümesine göre seçilir; test kümesine burada hiç bakılmaz. Bağlantı koparsa *Tümünü çalıştır* de: Drive bağlıysa biten modeller tekrar eğitilmez.")
code("""
for s in SEEDS:
    ck, h = CKPT / f"unet_seed{s}.pt", OUT / f"egitim_seed{s}.csv"
    if ck.exists(): print("seed", s, "hazır, atlandı"); continue
    yari = CKPT / f"yarim_seed{s}.pt"     # yarıda kesilen eğitim bitmiş model sanılmasın
    pd.DataFrame(unet.train_unet(busbra, s, yari, SIZE, EPOCHS, batch=8 if SMOKE else 16, weights=None if SMOKE else "imagenet",
                                 workers=0 if SMOKE else 2, device=DEVICE)).to_csv(h, index=False)
    yari.replace(ck)
gecmis = pd.concat([pd.read_csv(f) for f in (OUT / f"egitim_seed{s}.csv" for s in SEEDS) if f.exists()] or [pd.DataFrame(columns=["seed", "epoch", "loss", "val_dice"])])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for s, g in gecmis.groupby("seed"):
    ax[0].plot(g.epoch, g.loss, label=f"model {s}"); ax[1].plot(g.epoch, g.val_dice, label=f"model {s}")
ax[0].set(title="Eğitim kaybı", xlabel="epoch"); ax[1].set(title="Doğrulama Dice", xlabel="epoch"); ax[1].legend(frameon=False)
kaydet("3_egitim")
modeller = unet.load_ensemble([CKPT / f"unet_seed{s}.pt" for s in SEEDS], DEVICE)
""")
md("""
## 7. Temel modeller ve adil karşılaştırma
SAM ve MedSAM lezyonun yerini **kendileri bulmaz**, bir kutu ister. Bu yüzden iki ayrı deney var:

- **U-Net kutusu → SAM/MedSAM (otomatik):** kutuyu U-Net tahmin eder. U-Net ile adil karşılaştırılabilir.
- **U-Net ensemble, cleaned:** U-Net çizimindeki küçük lekeler atılır. Kutu yönteminde de aynı filtre olduğu için en adil rakip budur.
- **Gerçek kutu → SAM/MedSAM (kopya çekiyor):** kutu uzman çiziminden gelir. Lezyonun yerini bildiği için yalnızca *üst sınırdır*, U-Net ile doğrudan yarıştırılmaz.

**Neden UltraSam ve MedSAM-3 yok?** UltraSam'in veri listesinde (US-43d) BUS-BRA, BrEaST ve BUSI'nin üçü de var; MedSAM-3 çalışmasında ise BUSI kullanılmış. Test görüntülerini önceden görmüş olabilecek bir modelin sonucu şişkin çıkardı. MedSAM'in eğitim verisinde de BUSI bulunma ihtimali var, bu yüzden MedSAM için asıl güvenilir dış test BrEaST'tir.
""")
md("### SAM ve MedSAM'e görüntü nasıl verilmeli?\nAyar seçimi yalnızca BUS-BRA **doğrulama** kümesinde yapılır, test kümelerine bakılmaz. İki modele de aynı seçenekler denenir. `alan_orani`: tahmin alanı / gerçek alan (1 idealdir).")
code("""
from tqdm.auto import tqdm
if SMOKE:
    sys.path.insert(0, os.environ["BUS_TESTS"]); from synthetic import tiny_sam
    agirlik = {"SAM": tiny_sam(), "MedSAM": tiny_sam()}
else:
    from transformers import SamModel
    agirlik = {"SAM": SamModel.from_pretrained("facebook/sam-vit-base"), "MedSAM": SamModel.from_pretrained("wanglab/medsam-vit-base")}
BICIM = {"imagenet, oran korunur": dict(stretch=False, clip=False, norm="imagenet"),
         "imagenet, kareye gerilir": dict(stretch=True, clip=False, norm="imagenet"),
         "0-1, oran korunur": dict(stretch=False, clip=False, norm="unit"),
         "0-1, kareye gerilir": dict(stretch=True, clip=False, norm="unit"),
         "0-1, kırpma, kareye gerilir": dict(stretch=True, clip=True, norm="unit")}
val = busbra[busbra.split == "val"]
val = val.sample(min(4 if SMOKE else 120, len(val)), random_state=0)
def dene(ad, bicim, pay):
    seg = sam.BoxSegmenter(agirlik[ad], "sam", DEVICE, margin=pay, **BICIM[bicim]); d, o = [], []
    for r in val.itertuples():
        img = data.read_gray(r.image); gt = data.read_mask(r.masks, img.shape); p, = seg(img, [sam.mask_to_boxes(gt, 0, None)])
        d.append(metrics.dice(p, gt)); o.append(p.sum() / gt.sum())
    return dict(model=ad, bicim=bicim, pay=pay, dice=np.mean(d), alan_orani=np.median(o))
satir = [dene(ad, b, 0) for ad in agirlik for b in tqdm(BICIM, desc=ad)]
for ad in agirlik:                       # en iyi biçimle kutu payı
    en = max((s for s in satir if s["model"] == ad), key=lambda s: s["dice"])["bicim"]
    satir += [dene(ad, en, p) for p in tqdm(([10] if SMOKE else [5, 10, 20, 30]), desc=ad + " pay")]
secim = pd.DataFrame(satir).sort_values(["model", "dice"], ascending=[True, False]); secim.to_csv(OUT / "sam_secim.csv", index=False); secim.round(3)
""")
code("""
eniyi = secim.groupby("model").first(); print(eniyi.round(3))
bolucular = {ad: sam.BoxSegmenter(agirlik[ad], "sam", DEVICE, margin=int(eniyi.pay[ad]), **BICIM[eniyi.bicim[ad]]) for ad in agirlik}
fig, ax = plt.subplots(2, 4, figsize=(14, 6.5)); ornek = val.head(4)
for k, r in enumerate(ornek.itertuples()):
    img = data.read_gray(r.image); gt = data.read_mask(r.masks, img.shape); kutu = sam.mask_to_boxes(gt, 0, None)
    for s, ad in enumerate(bolucular):
        p, = bolucular[ad](img, [kutu]); a = ax[s, k]; a.imshow(img, cmap="gray"); a.contour(gt, [.5], colors="#00e676", linewidths=1.3)
        if p.any(): a.contour(p, [.5], colors="#ffd600", linewidths=1.3)
        for x0, y0, x1, y1 in kutu: a.add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec="#29b6f6", lw=1))
        a.set_title(f"{ad} | Dice {metrics.dice(p, gt):.2f}", fontsize=9); a.axis("off")
plt.suptitle("Yeşil: uzman, sarı: model, mavi: verilen kutu"); plt.tight_layout(); kaydet("4a_sam_ornekleri")
""")
code("""
parca, guven = [], {}
for ad, df in testler.items():
    r, guven[ad] = ev.evaluate(df, modeller, bolucular, SIZE, DEVICE, progress=tqdm); parca.append(r)
sonuc = pd.concat(parca, ignore_index=True); sonuc.to_csv(OUT / "goruntu_bazinda.csv", index=False)
ozet = ev.summarise(sonuc); ozet.to_csv(OUT / "ozet.csv", index=False)
print("hd95_pct yalnızca boş olmayan tahminlerden hesaplanır (hd95_n); empty_pct ile birlikte oku.")
ozet.round(3)
""")
code("""
fig, ax = plt.subplots(1, len(testler), figsize=(14, 3.8), sharey=True, sharex=True)
for a, ad in zip(ax, testler):
    g = ozet[ozet.dataset == ad].iloc[::-1]
    for y, r in enumerate(g.itertuples()):
        c = "#9aa0a6" if r.kind == ev.ORACLE else "#1565c0"
        a.plot([r.ci_low, r.ci_high], [y, y], color=c, lw=2.5); a.plot(r.dice, y, "o", color=c, ms=7)
        a.annotate(f"{r.dice:.2f}", (r.dice, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    a.set_yticks(range(len(g)), g.method); a.set_ylim(-.5, len(g) - .3); a.set_title(f"{ad} ({g.images.iloc[0]} görüntü)"); a.set_xlabel("Ortalama Dice, %95 GA"); a.grid(axis="x", alpha=.25)
fig.text(0.5, -0.05, "Mavi: tam otomatik. Gri: lezyonun yeri modele verildi (üst sınır).", ha="center", fontsize=9)
kaydet("4_karsilastirma")
farklar = pd.concat([ev.paired_difference(sonuc, "U-Net box -> MedSAM", "U-Net ensemble, cleaned"),
                     ev.paired_difference(sonuc, "U-Net box -> SAM", "U-Net ensemble, cleaned"),
                     ev.paired_difference(sonuc, "U-Net ensemble", "U-Net (single)"),
                     ev.paired_difference(sonuc, "True box -> MedSAM", "True box -> SAM")], ignore_index=True)
farklar.to_csv(OUT / "farklar.csv", index=False)
print("difference = a - b. clear=False ise fark, belirsizlik payının içinde kalıyor."); farklar.round(3)
""")
md("""
## 8. Model yanıldığını biliyor mu?
Belirsizlik = modellerin çizimleri birbirinden ne kadar farklı. Bunu hesaplamak için doğru cevaba ihtiyaç yok. İşe yarıyorsa en belirsiz görüntüler çıkarıldığında kalanların Dice değeri yükselmeli.
""")
code("""
u = sonuc[sonuc.method == "U-Net ensemble"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9)); renk = dict(zip(testler, ["#1565c0", "#ef6c00", "#2e7d32"])); satir = []
for ad, g in u.groupby("dataset", sort=False):
    rho = metrics.uncertainty_quality(g.uncertainty, g.dice); kap, ort = metrics.risk_coverage(g.uncertainty, g.dice)
    c, a, n = guven[ad].curve(); k = n > 0; ece = guven[ad].ece()
    ax[0].scatter(g.uncertainty, g.dice, s=9, alpha=.45, color=renk[ad], label=f"{ad} (ρ={rho:.2f})")
    bas = int(len(kap) * .1); ax[1].plot(100*kap[bas:], ort[bas:], color=renk[ad], label=ad)
    ax[2].plot(c[k], a[k], "o-", ms=4, color=renk[ad], label=f"{ad} (ECE={ece:.2f})")
    i80 = max(0, int(np.ceil(.8 * len(kap))) - 1)
    satir.append(dict(dataset=ad, spearman=rho, ece=ece, lesion_pixels_p_below_001=guven[ad].missed(), empty_predictions=float(g["empty"].mean()), dice_all=ort[-1], dice_keep80=ort[i80]))
ax[0].set(title="Belirsizlik ve gerçek başarı", xlabel="Belirsizlik (model anlaşmazlığı)", ylabel="Dice")
ax[1].set(title="Belirsizleri uzmana bırakırsak", xlabel="Modelin karar verdiği görüntü (%)", ylabel="Ortalama Dice")
ax[2].plot([0, 1], [0, 1], "--", color="gray", lw=1); ax[2].set(title="Kalibrasyon (p > 0.01 pikseller)", xlabel="Modelin verdiği olasılık", ylabel="Gerçek oran")
for a in ax: a.legend(frameon=False, fontsize=8)
kaydet("5_belirsizlik")
bel = pd.DataFrame(satir); bel.to_csv(OUT / "belirsizlik.csv", index=False)
normal = busi_all[busi_all.label == "normal"]
oran, n_normal = ev.false_alarms(normal, modeller, SIZE, DEVICE)
print(f"Lezyon OLMAYAN {n_normal} görüntünün %{100*oran:.0f} kadarında model yine de lezyon çizdi (eğitimde hiç normal görüntü yoktu)."); bel.round(3)
""")
md("## 9. Örnekler: iyi, orta ve kötü\nÖrnekler elle seçilmez. Her veri setinden Dice sırasındaki en kötü %5, ortanca ve en iyi %5 noktası gösterilir. Yeşil: uzman, sarı: model.")
code("""
fig, ax = plt.subplots(3, 6, figsize=(15, 7.5))
for i, (ad, df) in enumerate(testler.items()):
    g = u[u.dataset == ad].sort_values("dice").reset_index(drop=True)
    for j, q in enumerate((.05, .5, .95)):
        s = g.iloc[int(q * (len(g) - 1))]; r = df[df.image_id == s.image_id].iloc[0]
        img = data.read_gray(r.image); p = unet.predict_members(modeller, img, SIZE, DEVICE).mean(0)
        a, b = ax[i, 2*j], ax[i, 2*j+1]
        a.imshow(img, cmap="gray"); a.contour(data.read_mask(r.masks, img.shape), [.5], colors="#00e676", linewidths=1.3)
        if (p > .5).any(): a.contour(p, [.5], colors="#ffd600", linewidths=1.3)
        a.set_title(f"{ad} %{100*q:.0f} | Dice {s.dice:.2f}", fontsize=9)
        b.imshow(metrics.entropy(p), cmap="inferno", vmin=0, vmax=1); b.set_title("belirsizlik", fontsize=9)
for a in ax.flat: a.axis("off")
plt.tight_layout(); kaydet("6_ornekler")
""")
md("## 10. Sonuçları paketle\nBu hücre `sonuclar.zip` dosyasını bilgisayarına indirir. Onu sohbete yükle.")
code("""
import platform, segmentation_models_pytorch, transformers
json.dump({"smoke": SMOKE, "size": SIZE, "epochs": EPOCHS, "seeds": SEEDS, "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
           "python": platform.python_version(), "torch": torch.__version__, "smp": segmentation_models_pytorch.__version__,
           "transformers": transformers.__version__, "busi_dedup": bilgi, "sam_secim": eniyi.reset_index().to_dict("records"), "drive": str(KOK), "cross_dataset_removed": capraz,
           "split": busbra.groupby("split").agg(images=("image", "size"), patients=("patient", "nunique")).to_dict("index"),
           "test_images": {k: len(v) for k, v in testler.items()}, "false_alarm_rate": oran, "normal_images": n_normal},
          open(OUT / "calisma.json", "w"), indent=2, ensure_ascii=False, default=float)
busbra[["image_id", "patient", "split"]].to_csv(OUT / "bolme.csv", index=False)
shutil.make_archive("sonuclar", "zip", OUT); print("sonuclar.zip hazır")
if not SMOKE:
    try:
        from google.colab import files; files.download("sonuclar.zip")
    except Exception as e: print("Soldaki dosya panelinden sonuclar.zip dosyasını elle indir:", e)
""")
md("## 11. (İsteğe bağlı) Web demosu\n`DEMO = True` yapıp çalıştır. Hasta kimliği içeren görüntü yükleme.")
code("""
DEMO = False
if DEMO:
    from app import make_demo
    make_demo(modeller, SIZE, DEVICE).launch()
""")
nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells): c["id"] = f"c{i:02d}"
nbf.validate(nb); nbf.write(nb, R / "notebook.ipynb"); print("ok", len(cells))
