# Model Architecture

The model adopts a Vision Mamba-based architecture for astronomical transient classification, aiming to distinguish real sources from bogus detections in ZTF observations.

The network consists of three main components:
**Image Embedding:** Extracts image features and converts them into tokens.
**Mamba Encoder:** Captures spatial feature relationships through bidirectional Mamba blocks.
**Classification Head:** Produces the final real-bogus classification.

The architecture combines convolutional feature extraction with Mamba-based sequence modeling.

Detailed training code, model weights, and hyperparameter settings are not included in this repository.
