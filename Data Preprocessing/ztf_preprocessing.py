
import numpy as np
import pandas as pd

from astropy.io import fits
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def load_ztf_fits_data(file_path, label_value, prefix):
    """
    Load ZTF image stamps and object identifiers from a FITS file.

    Each sample contains science, reference, and difference images.
    """

    with fits.open(file_path) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError("Invalid FITS table.")

        data_table = hdul[1].data

        raw_images = data_table["star_stamp"]
        raw_names = data_table["star_name"]

        names = pd.Series(raw_names)

        if len(names) == 0:
            raise ValueError("The FITS file contains no samples.")

        names = names.map(
            lambda x: (
                x.decode("utf-8", errors="ignore")
                if isinstance(x, (bytes, np.bytes_))
                else str(x)
            )
        ).str.strip()

        group_names = prefix + "_" + names

        processed_images = []

        for img in raw_images:
            img = np.asarray(img, dtype=np.float32)

            img = np.nan_to_num(
                img,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            if img.ndim != 3:
                raise ValueError(
                    f"Unexpected image dimensions: {img.shape}"
                )

            if img.shape[-1] == 3:
                img = np.transpose(img, (2, 0, 1))

            if img.shape[0] != 3:
                raise ValueError(
                    f"Expected three image channels, got {img.shape}"
                )

            processed_images.append(img)

        images = np.asarray(
            processed_images,
            dtype=np.float32
        )

        labels = np.full(
            len(images),
            label_value,
            dtype=np.float32
        )

        return images, labels, group_names.to_numpy()


def split_ztf_by_group(
    images,
    labels,
    groups,
    train_ratio=0.81,
    val_ratio=0.09,
    random_state=42
):
    """
    Split ZTF samples into training, validation, and test sets.

    Samples sharing the same object identifier are assigned
    to the same subset to prevent data leakage.
    """

    if not 0 < train_ratio < 1:
        raise ValueError("Invalid training ratio.")

    if not 0 < val_ratio < 1:
        raise ValueError("Invalid validation ratio.")

    if train_ratio + val_ratio >= 1:
        raise ValueError("Training and validation ratios must sum to less than 1.")

    test_ratio = 1.0 - train_ratio - val_ratio

    val_fraction = val_ratio / (val_ratio + test_ratio)

    if len(np.unique(groups)) <= 1:

        X_train, X_temp, y_train, y_temp, g_train, g_temp = (
            train_test_split(
                images,
                labels,
                groups,
                train_size=train_ratio,
                random_state=random_state
            )
        )

        X_val, X_test, y_val, y_test, g_val, g_test = (
            train_test_split(
                X_temp,
                y_temp,
                g_temp,
                train_size=val_fraction,
                random_state=random_state
            )
        )

    else:

        splitter = GroupShuffleSplit(
            n_splits=1,
            train_size=train_ratio,
            random_state=random_state
        )

        train_idx, temp_idx = next(
            splitter.split(images, labels, groups=groups)
        )

        X_train = images[train_idx]
        y_train = labels[train_idx]
        g_train = groups[train_idx]

        X_temp = images[temp_idx]
        y_temp = labels[temp_idx]
        g_temp = groups[temp_idx]

        splitter = GroupShuffleSplit(
            n_splits=1,
            train_size=val_fraction,
            random_state=random_state
        )

        val_idx, test_idx = next(
            splitter.split(X_temp, y_temp, groups=g_temp)
        )

        X_val = X_temp[val_idx]
        y_val = y_temp[val_idx]
        g_val = g_temp[val_idx]

        X_test = X_temp[test_idx]
        y_test = y_temp[test_idx]
        g_test = g_temp[test_idx]

    return (
        (X_train, y_train, g_train),
        (X_val, y_val, g_val),
        (X_test, y_test, g_test)
    )


def normalize_ztf_images(images):
    """
    Apply per-sample image standardization and clipping.
    """

    images = np.asarray(images, dtype=np.float32)

    mean = np.mean(
        images,
        axis=(1, 2, 3),
        keepdims=True
    )

    std = np.std(
        images,
        axis=(1, 2, 3),
        keepdims=True
    )

    std[std == 0] = 1e-8

    normalized = (images - mean) / std

    return np.clip(
        normalized,
        -3.0,
        3.0
    ).astype(np.float32)
