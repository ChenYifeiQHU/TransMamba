# TransMamba: Accurate and Scalable Real-Bogus Classification for Transient Detection

This repository contains the implementation and experimental materials of TransMamba, a Mamba-based framework for astronomical transient classification.

## 1. Overview

TransMamba is designed to distinguish real astronomical transient sources from bogus detections. This study investigates the application of Mamba-based sequence modeling to astronomical image classification.

The proposed framework integrates convolutional feature extraction with bidirectional selective state-space modeling for binary real-bogus classification.

## 2. Repository Structure

```text
TransMamba/
│
├── Data Preprocessing/
│   ├── README.md
│   ├── download_dataset.py
│   ├── lsst_preprocessing.py
│   └── ztf_preprocessing.py
│
├── Train-Inference/
│   ├── README.md
│   ├── evaluation_metrics.py
│   ├── inference.py
│   ├── requirements.txt
│   └── train.py
│
├── model/
│   ├── README.md
│   ├── LSST-fine-tune-model.pth
│   └── ZTF-pretrain-model.pth
│
├── .gitignore
│
└── README.md
```

## 3. Environment and Dependencies

### 3.1 Hardware and Software Environment

The experiments were conducted using the following hardware and software configuration:

| Component | Configuration |
|---|---|
| Operating System | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA RTX A5000 (24 GB VRAM) |
| Python | 3.10.18 |
| PyTorch | 2.9.1+cu129 |
| CUDA | 12.9 |
| cuDNN | 9.10.2 |
| NVIDIA Driver | 575.57.08 |

### 3.2 Python Dependencies

The additional Python dependencies used in the ZTF and LSST experimental scripts for data preprocessing, model training, performance evaluation, and visualization are listed below:

| Package | Version |
|---|---|
| NumPy | 2.0.1 |
| pandas | 2.3.0 |
| Astropy | 6.1.7 |
| scikit-learn | 1.7.0 |
| Matplotlib | 3.10.3 |
| Seaborn | 0.13.2 |
| tqdm | 4.67.1 |

## 4. Dataset

### ZTF Dataset

The ZTF datasets used in this study are derived from the dataset described in the following publication:

Liu, Y., Fan, L., et al. (2024). *Classification of real and bogus transients using active learning and semi-supervised learning.*

- Paper: https://arxiv.org/abs/2412.02409
- Original dataset repository: https://github.com/cherry0116/RB-C1000

The original ZTF datasets are not included in this repository. Researchers interested in obtaining the datasets should refer to the original repository or contact the authors of the above publication.

### LSST Dataset

This study uses LSST data obtained through the ALeRCE broker.

The LSST dataset used in this study is publicly available in FITS format through Google Drive. The dataset consists of two files:

- `LSST_real_Dataset.fits`: Real astronomical transients.
- `LSST_bogus_Dataset.fits`: Bogus detections.

The dataset can be downloaded from [Google Drive](https://drive.google.com/drive/folders/10qE5iCo-WireqJZDv26cAGkhKDhylrxa?usp=sharing).

A Python script for downloading LSST data from the ALeRCE broker is provided in the [Data Preprocessing](<Data Preprocessing/>) directory (`download_dataset.py`). The script supports downloading one selected passband at a time.

## 5. Model Architecture

The proposed TransMamba adopts a Vision Mamba-based architecture for astronomical transient classification. It integrates convolutional image feature extraction with bidirectional Mamba-based sequence modeling.

Further information about the model architecture is provided in the [model](model/) directory.

## 6. Data Preprocessing

The preprocessing procedures include FITS image loading, image processing, normalization, and dataset preparation.

Separate preprocessing scripts are provided for the ZTF and LSST datasets.

Further information is provided in the [Data Preprocessing](<Data Preprocessing/>) directory.

## 7. Training, Inference and Evaluation

The `Train-Inference` directory contains the scripts for model training, inference, and performance evaluation.

The main components include:

- `train.py`: TransMamba model training.
- `inference.py`: Model inference and prediction.
- `evaluation_metrics.py`: Calculation of model performance metrics.
- `requirements.txt`: Python dependencies required for the training and inference scripts.

Model performance is assessed using the following seven metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Matthews Correlation Coefficient (MCC)
- ROC-AUC
- Average Precision (AP)

The experimental evaluation is conducted over three independent runs. The mean and standard deviation are used to summarize the results.

Further information is provided in the [Train-Inference](Train-Inference/) directory.

## 8. Experimental Results

### 8.1 Main Results

The following table summarizes the classification performance on the ZTF and LSST datasets. All values are reported as mean ± standard deviation over three independent runs.

| Domain | Band | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | MCC (%) | AP (%) |
|---|---|---|---|---|---|---|---|
| ZTF | g | 98.76 ± 0.22 | 97.49 ± 0.68 | 98.53 ± 0.69 | 98.01 ± 0.37 | 97.11 ± 0.53 | 99.74 ± 0.14 |
| ZTF | r | 98.64 ± 0.49 | 98.25 ± 0.65 | 97.36 ± 1.14 | 97.80 ± 0.79 | 96.82 ± 1.14 | 99.57 ± 0.16 |
| LSST | g | 95.53 ± 0.32 | 95.17 ± 0.80 | 95.93 ± 0.23 | 95.55 ± 0.30 | 91.06 ± 0.64 | 99.01 ± 0.14 |
| LSST | r | 94.34 ± 0.53 | 94.98 ± 1.10 | 93.63 ± 0.41 | 94.30 ± 0.49 | 88.69 ± 0.10 | 98.76 ± 0.15 |
| LSST | i | 98.95 ± 0.36 | 99.36 ± 0.51 | 98.55 ± 0.36 | 98.95 ± 0.39 | 97.90 ± 0.71 | 99.89 ± 0.02 |
| LSST | u | 95.58 ± 2.39 | 93.48 ± 3.40 | 97.03 ± 2.12 | 95.21 ± 2.58 | 91.08 ± 4.73 | 98.95 ± 0.65 |
| LSST | y | 93.25 ± 1.20 | 92.20 ± 3.92 | 94.68 ± 6.06 | 93.25 ± 1.28 | 86.81 ± 2.28 | 98.59 ± 1.05 |
| LSST | z | 98.96 ± 0.44 | 99.11 ± 0.75 | 98.74 ± 0.82 | 98.93 ± 0.44 | 97.93 ± 0.87 | 99.84 ± 0.22 |

## 9. Code Availability

The source code is organized into the following directories:

- [Data Preprocessing](<Data Preprocessing/>): Contains scripts for LSST data downloading and ZTF and LSST data preprocessing.
- [Train-Inference](Train-Inference/): Contains the implementation of TransMamba model training, inference, and performance evaluation.
- [model](model/): Contains the ZTF pre-trained and LSST fine-tuned model checkpoints, together with documentation.

The training implementation supports configurable hyperparameters for different experimental settings.

This repository is intended to facilitate research reproducibility and support further investigations into astronomical transient classification.

## 10. Citation

If you use this work in your research, please cite the associated publication.

The full bibliographic information and publication details will be added upon publication.

## 11. Contact

For inquiries regarding the datasets, model implementation, or this research, please contact:

- **First Author:** chen_qhu@qq.com
- **Corresponding Author:** yutingwu@qhu.edu.cn
