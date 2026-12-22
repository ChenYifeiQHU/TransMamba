# TransMamba: Astronomical Transient Classification

This repository contains selected materials associated with our study on astronomical transient classification using a Mamba-based model.

## 1. Overview

TransMamba is designed to distinguish real astronomical transient sources from bogus detections. This study investigates the application of Mamba-based sequence modeling to astronomical image classification.

The proposed framework integrates convolutional feature extraction with bidirectional selective state-space modeling for binary real-bogus classification.

## 2. Repository Structure

```text
TransMamba/
│
├── model/
│   ├── README.md
│   ├── ZTF-pretain-model.pth
│   └── LSST-fine-tune-model.pth
│
├── preprocessing/
│   ├── README.md
│   └── Download_dataset.py
│
├── evaluation/
│   └── README.md
│
├── results/
│   └── README.md
│
├── public_code/
│   ├── README.md
│   ├── evaluation_metrics.py
│   ├── lsst_preprocessing.py
│   ├── model_inference.py
│   ├── train_transmamba.py
│   ├── ztf_preprocessing.py
│   └── requirements.txt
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

A Python script for downloading LSST data from the ALeRCE broker is provided in the [preprocessing](preprocessing/) directory (`Download_dataset.py`). The script supports downloading one selected passband at a time.

## 5. Model Architecture

The proposed TransMamba adopts a Vision Mamba-based architecture for astronomical transient classification. It integrates convolutional image feature extraction with bidirectional Mamba-based sequence modeling.

Further information about the model architecture is provided in the [model](model/) directory.

## 6. Data Preprocessing

The preprocessing procedures include FITS image loading, image processing, normalization, and dataset preparation.

Further information is provided in the [preprocessing](preprocessing/) directory.

## 7. Evaluation

Model performance is assessed using the following seven metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Matthews Correlation Coefficient (MCC)
- ROC-AUC
- Average Precision (AP)

The experimental evaluation is conducted over three independent runs. The mean and standard deviation are used to summarize the results.

Details are provided in the [evaluation](evaluation/) directory.

## 8. Experimental Results

The experimental results and statistical summaries are provided in the [results](results/) directory.

## 9. Code Availability

Selected Python modules and utilities are provided in the [public_code](public_code/) directory.

The [public code package](public_code/TransMamba_Public_Code.zip) includes selected data preprocessing, model inference, and evaluation utilities.

Selected pre-trained model checkpoints are provided in the [model](model/) directory for research reference and model evaluation.

The complete TransMamba model implementation, internal training procedures, and detailed training configurations are not included in this public release.

This repository is intended to document the research methodology and provide selected materials for research reference.

## 10. Citation

If you use this work in your research, please cite the associated publication.

The full bibliographic information and publication details will be added upon publication.

## 11. Contact

For inquiries regarding the datasets, model implementation, or this research, please contact:

- **First Author:** chen_qhu@qq.com
- **Corresponding Author:** yutingwu@qhu.edu.cn
