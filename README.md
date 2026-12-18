# TransMamba: Astronomical Transient Classification

This repository contains selected materials associated with our study on astronomical transient classification using a Mamba-based model.

## 1. Overview

TransMamba is designed to distinguish real astronomical transient sources from bogus detections. This study investigates the application of Mamba-based sequence modeling to astronomical image classification.

The proposed framework integrates convolutional feature extraction with bidirectional selective state-space modeling for binary real-bogus classification.

## 2. Repository Structure

```text

Astronomical-Transient-Classification/
│
├── model/
│   ├── README.md
│   ├── best_model1.pth
│   └── best_model2.pth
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
│   └── TransMamba_Public_Code.zip
│
├── .gitignore
│
└── README.md

```

## 3. Dataset

### ZTF Dataset

The ZTF datasets used in this study are derived from the dataset described in the following publication:

Liu, Y., Fan, L., et al. (2024). *Classification of real and bogus transients using active learning and semi-supervised learning.*

- Paper: https://arxiv.org/abs/2412.02409
- Original dataset repository: https://github.com/cherry0116/RB-C1000

The original ZTF datasets are not included in this repository. Researchers interested in obtaining the datasets should refer to the original repository or contact the authors of the above publication.


### LSST Dataset

This study uses LSST data obtained through the ALeRCE broker.

A selected subset of the LSST dataset will be publicly released through Zenodo, covering all six photometric passbands (u, g, r, i, z, and y). The released data will include only a portion of the available samples in each passband and do not represent the complete LSST dataset.

The complete LSST dataset is not included in this repository. Researchers interested in obtaining additional data or information may contact the first author.

A Python script for downloading LSST data from the ALeRCE broker is provided in the [preprocessing](preprocessing/) directory (`Download_dataset.py`). The script supports downloading one selected passband at a time.


## 4. Model Architecture

The proposed TransMamba adopts a Vision Mamba-based architecture for astronomical transient classification. It integrates convolutional image feature extraction with bidirectional Mamba-based sequence modeling.

Further information about the model architecture is provided in the [model](model/) directory.

## 5. Data Preprocessing

The preprocessing procedures include FITS image loading, image processing, normalization, and dataset preparation.

Further information is provided in the [preprocessing](preprocessing/) directory.

## 6. Evaluation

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

## 7. Experimental Results

The experimental results and statistical summaries are provided in the [results](results/) directory.

## 8. Code Availability

Selected Python modules and utilities are provided in the [public_code](public_code/) directory.

The [public code package](public_code/TransMamba_Public_Code.zip) includes selected data preprocessing, model inference, and evaluation utilities.

The complete TransMamba model implementation, internal training procedures, trained model weights, and detailed training configurations are not included in this public release.

This repository is intended to document the research methodology and provide selected materials for research reference.

## 9. Citation

If you use this work in your research, please cite the associated publication.

The full bibliographic information and publication details will be added upon publication.

## 10. Contact

For inquiries regarding the complete LSST dataset or this research, please contact the first author.
