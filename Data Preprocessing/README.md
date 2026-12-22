# Data Preprocessing

This directory contains the data preprocessing scripts used in the TransMamba framework for astronomical transient classification.

The preprocessing pipeline mainly includes:

- FITS image loading and data extraction.
- Image preprocessing and normalization.
- Organization of real and bogus transient samples.
- Dataset preparation and partitioning.
- LSST dataset downloading through the ALeRCE broker.

Separate preprocessing scripts are provided for the ZTF and LSST datasets.

The preprocessing procedures are designed to provide consistent input data for subsequent model training and evaluation.
