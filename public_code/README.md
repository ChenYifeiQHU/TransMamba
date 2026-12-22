# Public Code

This directory contains the public code components of the TransMamba framework for astronomical transient classification.

## Contents

| File | Description |
|---|---|
| `ztf_preprocessing.py` | ZTF data preprocessing and dataset splitting |
| `lsst_preprocessing.py` | LSST data preprocessing and dataset splitting |
| `train_transmamba.py` | TransMamba model architecture, ZTF training, and best model selection |
| `model_inference.py` | Model inference and binary classification |
| `evaluation_metrics.py` | Classification performance evaluation |
| `requirements.txt` | Required Python dependencies |

## Installation

Install the required dependencies using:

    pip install -r requirements.txt

## Notes

Experiment-specific hyperparameter configurations are not included in this public release.

For experimental details, datasets, and environmental configurations, please refer to the [main README](../README.md) and the associated research paper.
