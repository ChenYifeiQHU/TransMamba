# TransMamba: Astronomical Transient Classification

This repository contains selected materials associated with our study on astronomical transient classification using a Mamba-based model.

## 1. Overview

TransMamba is designed to distinguish real astronomical transient sources from bogus detections. The study investigates the application of Mamba-based sequence modeling to astronomical image classification.

The model combines image feature extraction and Mamba-based feature modeling for binary real-bogus classification.

## 2. Repository Structure

```text
Astronomical-Transient-Classification/
│
├── model/
│   └── README.md
│
├── preprocessing/
│   └── README.md
│
├── evaluation/
│   └── README.md
│
├── results/
│   └── README.md
│
└── README.md
```

## 3. Dataset

### ZTF Dataset

The ZTF dataset used in this study is not included in this repository. Information about its source and availability is provided through the relevant publications and original data resources.

### LSST Dataset

A randomly selected subset of the LSST dataset will be released through Zenodo. The released data represent only a portion of the complete dataset.

Researchers interested in obtaining the complete LSST dataset may contact the first author.

## 4. Model Architecture

The proposed model adopts a Vision Mamba-based architecture for astronomical transient classification. It combines convolutional image feature extraction with Mamba-based sequence modeling.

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

This repository provides selected materials describing the proposed method, data processing procedures, and evaluation methodology.

The complete training implementation, trained model weights, and selected experimental configurations are not included in this release.

The repository is intended to document the research methodology and provide access to the materials selected for public release.

## 9. Citation

If you use this work in your research, please cite the associated publication.

The full bibliographic information and publication details will be added upon publication.

## 10. Contact

For inquiries regarding the complete LSST dataset or this research, please contact the first author.
