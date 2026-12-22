
import os
import re
import numpy as np

from astropy.io import fits


def decode_sample_ids(raw_ids):
    """Decode sample identifiers from FITS table data."""

    ids = []

    for value in raw_ids:
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode("utf-8", errors="ignore")

        ids.append(str(value).strip())

    return np.asarray(ids, dtype=object)


def extract_base_oid(sample_id):
    """
    Extract the base object identifier from a sample ID.
    A trailing SNR token is removed when present.
    """

    value = str(sample_id).strip()

    pattern = re.compile(
        r"^(?P<oid>.+?)[_\-\s]*snr[_\-\s=]*"
        r"(?P<snr>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)$",
        re.IGNORECASE
    )

    match = pattern.match(value)

    if match:
        return match.group("oid").strip("_- ")

    return value


def prepare_lsst_image(image):
    """Convert an image into a consistent channel-first format."""

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 3:
        raise ValueError(
            f"Expected a three-dimensional image, got {image.shape}"
        )

    if image.shape[-1] == 3:
        image = np.transpose(image, (2, 0, 1))

    elif image.shape[0] != 3:
        raise ValueError(
            f"Cannot identify three image channels: {image.shape}"
        )

    return np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    ).astype(np.float32)


def load_lsst_fits_data(file_path, label_value):
    """
    Load LSST images and sample identifiers from a FITS file.

    The first table column stores sample identifiers.
    The second table column stores image data.
    """

    if not os.path.isfile(file_path):
        raise FileNotFoundError(file_path)

    with fits.open(file_path, memmap=False) as hdul:

        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError("No valid FITS table found.")

        table = hdul[1].data
        columns = list(table.columns.names)

        if len(columns) < 2:
            raise ValueError(
                "FITS table must contain an ID column and an image column."
            )

        sample_ids = decode_sample_ids(table[columns[0]])
        raw_images = table[columns[1]]

        images = np.asarray(
            [prepare_lsst_image(img) for img in raw_images],
            dtype=np.float32
        )

    if len(sample_ids) != len(images):
        raise ValueError("Sample ID and image counts do not match.")

    labels = np.full(
        len(images),
        int(label_value),
        dtype=np.int64
    )

    return images, labels, sample_ids


def split_lsst_by_oid(
    sample_ids,
    train_ratio=0.10,
    val_ratio=0.05,
    random_state=None
):
    """
    Split LSST samples by object identifier.

    Default proportions:
        Training: 10%
        Validation: 5%
        Testing: 85%

    Samples sharing the same base OID remain in the same subset.
    """

    if not 0 < train_ratio < 1:
        raise ValueError("Invalid training ratio.")

    if not 0 < val_ratio < 1:
        raise ValueError("Invalid validation ratio.")

    if train_ratio + val_ratio >= 1:
        raise ValueError(
            "Training and validation ratios must sum to less than 1."
        )

    base_oids = np.asarray(
        [extract_base_oid(x) for x in sample_ids],
        dtype=object
    )

    unique_oids = np.unique(base_oids)

    if len(unique_oids) < 3:
        raise ValueError(
            "At least three unique object identifiers are required."
        )

    rng = np.random.default_rng(random_state)
    rng.shuffle(unique_oids)

    total = len(unique_oids)

    n_train = max(1, int(total * train_ratio))
    n_val = max(1, int(total * val_ratio))

    if n_train + n_val >= total:
        raise ValueError(
            "Not enough unique identifiers for the requested split."
        )

    train_oids = unique_oids[:n_train]
    val_oids = unique_oids[n_train:n_train + n_val]
    test_oids = unique_oids[n_train + n_val:]

    train_idx = np.flatnonzero(
        np.isin(base_oids, train_oids)
    )

    val_idx = np.flatnonzero(
        np.isin(base_oids, val_oids)
    )

    test_idx = np.flatnonzero(
        np.isin(base_oids, test_oids)
    )

    return {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx
    }


def normalize_lsst_image(image):
    """Apply per-image standardization and clipping."""

    image = np.asarray(image, dtype=np.float32)

    mean = np.mean(image)
    std = np.std(image)

    if std == 0:
        std = 1e-8

    image = (image - mean) / std

    return np.clip(
        image,
        -3.0,
        3.0
    ).astype(np.float32)
