# Dataset attribution

Starter sample: **CIFAKE**, Jordan J. Bird and Ahmad Lotfi. The dataset contains real CIFAR-10 images and synthetic images generated to correspond to CIFAR-10 classes using Stable Diffusion 1.4. This project downloads a small sample from the dataset's `test` split and records source paths in `data/sample_manifest.json`.

- Author dataset repository and description: https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images
- Download mirror used by `download_sample.py`: https://huggingface.co/datasets/batgre/CIFAKE
- CIFAKE paper: Bird, J. J. & Lotfi, A. (2024). “CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images.” IEEE Access. https://doi.org/10.1109/ACCESS.2024.3356122
- Real-image source: Krizhevsky, A. & Hinton, G. (2009). CIFAR-10.
- The dataset authors state the dataset is published under the MIT license. See their repository for the license and required citations.

CIFAKE images are only 32×32 pixels and the synthetic examples come from Stable Diffusion 1.4. Results on this sample do not establish accuracy on modern high-resolution images or other generators.
