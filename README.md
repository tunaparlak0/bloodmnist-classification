# Blood Cell Classification with CNNs and a Vision Transformer (BloodMNIST)

Deep Learning course project — **Tuna Parlak, Arda Timuçin Acar, İbrahim Yılmaz**

We classify microscope images of single peripheral blood cells into **8 cell types** and compare three models:
a CNN trained from scratch, an ImageNet pre-trained ResNet-18 and an ImageNet pre-trained Vision Transformer (DeiT-S).
Besides accuracy, we analyze *where* the models look (Grad-CAM) and *how robust* they are to blur, noise and stain-color shifts.

Everything — code, figures, results and discussion — is in one notebook:
**[`bloodmnist_classification.ipynb`](bloodmnist_classification.ipynb)**

## Dataset

[BloodMNIST](https://medmnist.com/) (MedMNIST v2 / MedMNIST+), based on the peripheral blood cell dataset of Acevedo et al. (2020):

- 17,092 RGB images (we use the **128×128** version), one centered cell per image
- 8 classes: basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, platelet
- Official split: 11,959 train / 1,712 validation / 3,421 test
- All cells are **normal** cells from one hospital (Hospital Clinic of Barcelona, CellaVision DM96)

The notebook downloads the data automatically with the `medmnist` package; no data is stored in this repository.

## Models

| Model | Type | Initialization | Parameters |
|---|---|---|---|
| BloodCNN | CNN written from scratch (4 conv blocks + global average pooling) | random | 1.18 M |
| ResNet-18 | residual CNN | ImageNet pre-trained | 11.18 M |
| DeiT-S | Vision Transformer (16×16 patches, 12 blocks, 6 heads) | ImageNet pre-trained | 21.62 M |

Training: AdamW, cosine learning-rate schedule, cross-entropy loss, mixed precision, early stopping on the validation loss
(patience 5). Augmentation: flips, 90° rotations, small brightness/contrast/saturation changes.

## Results (official test set, 3,421 images)

| Model | Accuracy | Macro-F1 | Macro AUC |
|---|---|---|---|
| BloodCNN (from scratch) | 96.99 % | 0.968 | 0.9989 |
| **ResNet-18** | **99.18 %** | **0.993** | 0.9994 |
| DeiT-S | 98.89 % | 0.990 | **0.9996** |
| *MedMNIST v2 paper, best result (Google AutoML Vision)* | *96.6 %* | – | *0.998* |

The published baselines were trained on 28×28 images (their "224" results are upsampled 28×28 images), while our models
see real 128×128 images, so the comparison is not fully like-for-like.

![Test accuracy](figures/test_accuracy.png)

### Key findings

- **Transfer learning helps:** ImageNet pre-training reduces the test errors from about 103 (BloodCNN) to 28 (ResNet-18).
- **CNN vs. Transformer:** ResNet-18 and DeiT-S are practically equal in accuracy (a difference of about 10 images).
- **Remaining errors are biologically meaningful:** 19 of ResNet-18's 28 errors are between neutrophils and immature
  granulocytes — neighboring maturation stages of the same cell line.
- **Accuracy ≠ robustness:** under Gaussian noise (std 0.10) ResNet-18 drops from 99.2 % to 17 %, while DeiT-S stays at
  97.9 %. A hue shift (simulating a different staining) hurts all models: DeiT-S 67 %, ResNet-18 42 %, BloodCNN 24 %.

![Robustness](figures/robustness.png)

![Grad-CAM](figures/gradcam.png)

More figures: [training curves](figures/training_curves.png), [confusion matrix of ResNet-18](figures/confusion_matrix_resnet18.png).

## How to run

The notebook was run on **Kaggle** (GPU T4, Internet on); Google Colab with a T4 GPU works as well.
A full run takes about 15 minutes (data download ≈ 4 min, training of the three models ≈ 8 min).

1. Open the notebook on Kaggle (*File → Import Notebook*) or Colab.
2. Select a GPU and enable internet access (needed for the data and the pre-trained weights).
3. *Run All*.

Locally (with a CUDA GPU):

```bash
pip install -r requirements.txt
jupyter notebook bloodmnist_classification.ipynb
```

Random seeds are fixed, but some GPU operations are non-deterministic, so a re-run can differ slightly in the last digits.

## Limitations

The data come from a single hospital and device and contain only normal cells, so the models are **not suitable for
clinical use**. See Section 5 of the notebook for the full discussion of limitations and possible improvements.

## References

1. J. Yang et al., "MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, 2023.
2. A. Acevedo et al., "A dataset of microscopic peripheral blood cell images for development of automatic recognition systems," *Data in Brief*, 2020.
3. K. He et al., "Deep residual learning for image recognition," *CVPR*, 2016.
4. H. Touvron et al., "Training data-efficient image transformers & distillation through attention," *ICML*, 2021.
5. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *ICCV*, 2017.

The BloodMNIST data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## License

Copyright (c) 2026 Tuna Parlak. All rights reserved. The source code is public for viewing only and may not be used, copied, modified or distributed without written permission; see [LICENSE](LICENSE) for details.
