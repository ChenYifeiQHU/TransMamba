Model Architecture
The model adopts a Vision Mamba-based architecture for astronomical transient classification, aiming to distinguish real sources from bogus detections in ZTF observations.
The network consists of three main components:①Image Embedding: Extracts image features and converts them into a sequence of tokens.②Mamba Encoder: Uses bidirectional Mamba blocks to capture spatial feature relationships and obtain contextual representations.③Classification Head: Processes the extracted features and produces the final real-bogus classification.
The architecture combines convolutional feature extraction with Mamba-based sequence modeling for image classification.
This directory provides an overview of the model architecture. The complete training code, model weights, and detailed hyperparameter settings are not publicly released.
