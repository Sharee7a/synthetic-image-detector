# Synthetic Image Lab

A local educational computer-vision project for studying whether simple image statistics distinguish real photographs from AI-generated images. It uses color histograms, gradient distributions, and block-DCT frequency summaries with a standardized logistic-regression classifier. This is a research baseline, **not a reliable test of image provenance**.

## Quick start (Windows PowerShell)

From this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python download_sample.py
python train.py
streamlit run app.py
```

The downloader puts 100 CIFAKE images in each of `data/real/` and `data/synthetic/`, and records their source paths in `data/sample_manifest.json`. CIFAKE's source and required citations are documented in `DATASET_ATTRIBUTION.md`. These are 32×32 images from CIFAR-10 and Stable Diffusion 1.4; treat the resulting model as a code demo, not a general-purpose detector.

## Add your own labeled images

Add images to the existing `real/` and `synthetic/` folders, or replace the sample. For a grouped holdout, put each source, subject, or generator in its own immediate subfolder:

```text
data/
  real/
    camera_set_a/*.jpg
    camera_set_b/*.jpg
  synthetic/
    generator_a/*.png
    generator_b/*.png
```

Use balanced, diverse images; avoid near-duplicates. The trainer requires at least eight readable images in each class. Use datasets whose licenses permit your intended use, and record source, license, generator/version, and transformations.

## Train and launch

`python train.py` makes a stratified random holdout split, reports accuracy, ROC AUC, and a confusion matrix, then saves `artifacts/detector.joblib`. Random image splits can overstate generalization. If your images are organized into at least two source folders per class, use `python train.py --group-split` to keep each immediate source folder wholly in train or holdout. The app's sidebar offers the same option.

## Score one image

```powershell
python predict.py path\to\image.jpg
```

The Streamlit app provides the same analysis in a browser. Uploaded images are processed locally. Its feature contribution chart summarizes the linear model's strongest inputs; it does not highlight pixels or establish causal evidence.

## Evaluate on a separate collection

Put a genuinely separate test collection under a folder containing `real/` and `synthetic/` subfolders, ideally using generators and sources absent from training:

```powershell
python evaluate.py --data path\to\separate_test_data
```

The report includes accuracy, ROC AUC, per-class metrics, and a confusion matrix. Do not tune against this set and then present it as an untouched final evaluation.

## Limitations

The score is a model output under its training distribution, not a calibrated probability of image origin. Compression, resizing, screenshots, edits, camera pipelines, subject matter, and generator fingerprints can become shortcuts. New generators may defeat the classifier. Treat results as an experiment, never as proof or as a basis for consequential decisions.
