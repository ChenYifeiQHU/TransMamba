# Model Architecture

TransMamba is a Mamba-based architecture designed for astronomical transient real-bogus classification.

The model combines convolutional feature extraction, tokenization, and bidirectional selective state-space modeling to capture local image features and global spatial context.

## Pre-trained Models

Two pre-trained model checkpoints obtained from training on the ZTF dataset are provided in this directory:

- `ZTF-pretain-model.pth`
- `LSST-fine-tune-model.pth`

These checkpoints are provided for research reference and model evaluation.

## Notes

The complete model implementation and training code are not included in this repository.
