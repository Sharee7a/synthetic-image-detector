# Advanced track: generalization and robustness

This track compares two learned classifiers:

- **ViT-B/16:** a pretrained Vision Transformer fine-tuned for real versus synthetic images.
- **Frequency model:** a pretrained ResNet spatial branch fused with a CNN that reads the image's Fourier magnitude spectrum.

The experiment is built around a stricter question than the starter: do the models work on sources and generators that were not used for training, and what happens after common image edits?

## Data layout

The sample downloaded by `download_sample.py` is CIFAKE (one generator, 32×32 images), so it is **not enough** for this experiment. Prepare a larger, higher-resolution collection and keep each real-image source and synthetic generator in its own folder:

```text
data/advanced/
  train/
    real/<photo-source>/*.jpg
    synthetic/<generator-name>/*.jpg
  validation/
    real/<different-photo-source>/*.jpg
    synthetic/<different-generator>/*.jpg
  test/
    real/<new-photo-source>/*.jpg
    synthetic/<generator-never-trained-on>/*.jpg
```

Use at least two different generator folders in `train/synthetic`, plus at least one distinct generator in each of validation and test. Keep source folders disjoint across all three splits. The loader checks this before training. Use images with licenses that permit your use, and keep a record of where each folder came from.

The model will not claim that an image is synthetic because it came from a named generator. Folder names are used only for split checks and per-source evaluation.

## Install and train

From the project root, activate the environment from the main README, then install the optional deep-learning dependencies:

```powershell
python -m pip install -r requirements-advanced.txt
python advanced\train.py --arch vit
python advanced\train.py --arch frequency
```

Both models use ImageNet-pretrained weights by default, downloaded by torchvision on first run. A CUDA GPU is strongly recommended. On CPU, training a ViT can be very slow; use `--cpu` only when you need to force CPU execution. To skip pretrained weights (and avoid the model download), add `--no-pretrained`.

Training selects the checkpoint by validation ROC AUC and fits a temperature on validation logits for calibrated scores. The test data is not used until evaluation. Checkpoints are written to `artifacts/advanced_vit.pt` and `artifacts/advanced_frequency.pt`.

## Evaluate the held-out generators

```powershell
python advanced\evaluate.py --checkpoint artifacts\advanced_vit.pt
python advanced\evaluate.py --checkpoint artifacts\advanced_frequency.pt
python advanced\compare.py --vit results\vit_robustness.json --frequency results\frequency_robustness.json
```

Evaluation reports clean performance and performance after JPEG compression (quality 70 and 40), downscaling and resizing, and blur. Each report includes accuracy, balanced accuracy, ROC AUC, Brier score, expected calibration error, and accuracy per source or generator. Results are written under `results/`.

A strong result on this one test set is still only evidence about these sources, generators, and transformations. Keep the test set untouched until model choices are final, and report failures as well as aggregate scores.

For a named held-out benchmark, the authors' [DiTFake dataset](https://huggingface.co/datasets/lioooox/DiTFake) includes real COCO images and synthetic images from Flux, PixArt, and Stable Diffusion 3. Its dataset card lists 30,000 images (about 23.9 GB). It is not downloaded by this project; map its labels and generator names into the folder layout above, and review the dataset and underlying COCO terms before use.
