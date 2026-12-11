# Pneumonia Detection from Chest X-rays with Transfer Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/Pneumonia-Detection-Chest-XRay/blob/main/pneumonia_detection.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-MobileNetV2-blue)
![Level](https://img.shields.io/badge/level-intermediate-orange)

A convolutional neural network that tells **normal** paediatric chest X-rays from X-rays showing **pneumonia**. It uses
transfer learning from an ImageNet-pretrained **MobileNetV2**. Evaluation focuses on **recall for each class**, and
Grad-CAM shows which image regions the model relies on.

## Results (official test set, 624 images)

| Metric | Threshold 0.5 | Screening threshold (tuned on validation) |
|---|---|---|
| ROC-AUC | **0.962** (95 % CI 0.947–0.976) | (same) |
| **Recall PNEUMONIA** (sensitivity) | 0.918 | **0.979** |
| **Recall NORMAL** (specificity) | 0.863 | 0.722 |
| Precision PNEUMONIA | 0.918 | 0.855 |
| Accuracy | 0.897 | 0.883 |

![Confusion matrix, ROC and PR curves](figures/confusion_roc_pr.png)

The screening threshold misses only **8 of 390** pneumonia cases, at the cost of more false alarms on healthy children.
The default threshold gives a balanced trade-off. The notebook explains why the two differ: the official test set is
distributed differently from the training data.

### Where does the model look?
![Grad-CAM](figures/gradcam.png)

For pneumonia, Grad-CAM highlights opacities **inside the lung fields**. For normal images, some attention falls on corner
markers (e.g. the "R" label), a known shortcut risk in this dataset.

## Data

**Chest X-Ray Images (Pneumonia)**, Kermany et al., *Cell* 2018. It contains 5,856 anterior-posterior chest X-rays of children aged 1–5
from Guangzhou Women and Children's Medical Center, labelled NORMAL or PNEUMONIA by expert physicians.
The images are loaded from the Hugging Face mirror [`hf-vision/chest-xray-pneumonia`](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) (CC BY 4.0).

| Split | NORMAL | PNEUMONIA |
|---|---|---|
| Train (official) | 1,341 | 3,875 |
| Test (official) | 234 | 390 |

![Examples](figures/examples.png)

## Method
1. **Validation set**: the official one has only 16 images, so a stratified 10 % of the training set is used instead. The official test set is used once.
2. **Pre-processing**: greyscale stacked to 3 channels, 224 × 224, ImageNet normalisation.
3. **Augmentation**: random crop and zoom, rotation (±10°), shifts, and brightness/contrast jitter. There are **no horizontal flips**, because chest anatomy is not left-right symmetric.
4. **Model**: MobileNetV2 (`timm`, ImageNet weights) with a new 2-class head.
5. **Two-stage training**: (i) the head only, with the backbone frozen; (ii) fine-tuning of the last blocks with a lower learning rate, cosine schedule and AdamW. Mixed precision is used on a GPU.
6. **Class imbalance**: a class-weighted cross-entropy loss. The best epoch is chosen by validation ROC-AUC.
7. **Evaluation**: recall and precision per class, ROC/PR curves, bootstrap CIs, two decision thresholds, Grad-CAM, and the most confident errors.

![Training curves](figures/training_curves.png)

## Run it

**Google Colab:** click the badge, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all* (about 10–15 minutes).

**Locally (with an NVIDIA GPU):**
```bash
git clone https://github.com/Sadia-Sultana-Tithi/Pneumonia-Detection-Chest-XRay.git
cd Pneumonia-Detection-Chest-XRay
# install PyTorch with CUDA first: see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
jupyter notebook pneumonia_detection.ipynb
```
With a GPU the notebook trains for 3 + 8 epochs; the saved run used 2 + 4 epochs on a CPU. Set `QUICK_RUN = True` for a smoke test.

## Limitations
- Paediatric images from a single hospital; the test-set distribution differs from the training set.
- Bacterial and viral pneumonia are not distinguished, and there is no external validation.
- This is a research and portfolio project, **not a medical device**.

## Reference
Kermany D.S. et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell 172(5), 2018.

## Author
**Sadia Sultana**
