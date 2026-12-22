"""
Download LSST cutout stamps from the ALeRCE broker.

The script downloads one LSST passband per execution. Configure TARGET_BAND
and the other settings in the USER CONFIGURATION section before running.

Each selected detection is saved as:
    sci.fits   science image
    ref.fits   reference/template image
    diff.fits  difference image
    info.txt   metadata for the detection

The downloader preserves the selection logic used in the original script:
- Exclude configured classes (bogus by default).
- Keep objects with probability > PROB_THRESHOLD.
- Select up to three detections per object and band by SNR:
  one detection -> only; two -> low and high; three or more -> low, middle,
  and high.
- Count an object as completed for the selected band when at least one
  complete stamp triplet is available.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

from alerce.core import Alerce


# =============================================================================
# USER CONFIGURATION
# =============================================================================

# Download exactly one passband per execution: "u", "g", "r", "i", "z", or "y".
TARGET_BAND = "u"

# Maximum number of distinct OIDs to complete in the selected passband.
TARGET_OID_LIMIT = 

# Output directory. Relative paths make the script portable across computers.
SAVE_ROOT = Path("LSST_downloads")

# Object-selection settings.
PROB_THRESHOLD = 0.95
EXCLUDE_CLASSES = {"bogus"}

# Query pagination.
START_PAGE = 
END_PAGE = 
PAGE_SIZE = 

# Download settings.
MAX_WORKERS = 4
SLEEP_SECONDS = 0.1

# Scan existing complete samples at startup. Recommended for safe resumption.
COUNT_EXISTING_AS_COMPLETED = True

# Write failed requests to this file under SAVE_ROOT.
FAILURE_LOG_NAME = "download_failures.jsonl"

# Remove proxy environment variables if they interfere with ALeRCE requests.
CLEAR_PROXY_SETTINGS = True

VALID_BANDS = {"u", "g", "r", "i", "z", "y"}


# =============================================================================
# INITIALIZATION
# =============================================================================

TARGET_BAND = str(TARGET_BAND).strip().lower()
if TARGET_BAND not in VALID_BANDS:
    raise ValueError(
        f"TARGET_BAND must be one of {sorted(VALID_BANDS)}, got {TARGET_BAND!r}"
    )

if TARGET_OID_LIMIT <= 0:
    raise ValueError("TARGET_OID_LIMIT must be a positive integer.")

if PAGE_SIZE <= 0 or MAX_WORKERS <= 0:
    raise ValueError("PAGE_SIZE and MAX_WORKERS must be positive integers.")

if CLEAR_PROXY_SETTINGS:
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(proxy_key, None)

BAND_ROOT = SAVE_ROOT / f"{TARGET_BAND}_band"
BAND_ROOT.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("lsst_downloader")

state_lock = Lock()
failure_lock = Lock()

completed_oids: set[str] = set()
claimed_oids: set[str] = set()
checked_oid_count = 0
downloaded_sample_count = 0
failed_items: list[dict[str, Any]] = []


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def safe_float(value: Any) -> float | None:
    """Convert a value to a finite float; return None if conversion fails."""
    try:
        if value is None:
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def is_complete_sample(sample_dir: Path) -> bool:
    """Return True only when all three non-empty FITS files are present."""
    required_files = ("sci.fits", "ref.fits", "diff.fits")
    return all(
        (sample_dir / filename).is_file()
        and (sample_dir / filename).stat().st_size > 0
        for filename in required_files
    )


def extract_oid(sample_dir: Path) -> str | None:
    """Read the OID from info.txt, falling back to the sample directory name."""
    info_path = sample_dir / "info.txt"

    if info_path.is_file():
        try:
            with info_path.open("r", encoding="utf-8") as file:
                for line in file:
                    if line.startswith("oid:"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            logger.warning("Could not read metadata file: %s", info_path)

    # Directory format: OID_measurementID_band_snrLabel
    parts = sample_dir.name.rsplit("_", 3)
    if len(parts) == 4 and parts[-2].lower() == TARGET_BAND:
        return parts[0]

    return None


def scan_existing_oids() -> set[str]:
    """Find OIDs that already have at least one complete sample triplet."""
    existing: set[str] = set()

    if not BAND_ROOT.exists():
        return existing

    for directory in BAND_ROOT.iterdir():
        if not directory.is_dir() or not is_complete_sample(directory):
            continue

        oid = extract_oid(directory)
        if oid:
            existing.add(oid)

    return existing


def select_detections_by_snr(
    detections: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """
    Select representative detections for one OID in the target band.

    One valid detection: only
    Two valid detections: low + high
    Three or more: low + middle + high
    """
    valid: list[dict[str, Any]] = []
    seen_measurement_ids: set[str] = set()

    for detection in detections:
        measurement_id = detection.get("measurement_id")
        snr_value = safe_float(detection.get("snr"))

        if measurement_id is None or snr_value is None:
            continue

        measurement_key = str(measurement_id)
        if measurement_key in seen_measurement_ids:
            continue

        seen_measurement_ids.add(measurement_key)

        item = dict(detection)
        item["_snr_float"] = snr_value
        valid.append(item)

    valid.sort(key=lambda item: item["_snr_float"])

    if len(valid) == 0:
        return []
    if len(valid) == 1:
        return [("only", valid[0])]
    if len(valid) == 2:
        return [("low", valid[0]), ("high", valid[-1])]

    return [
        ("low", valid[0]),
        ("mid", valid[len(valid) // 2]),
        ("high", valid[-1]),
    ]


def reserve_oid(oid: str) -> bool:
    """Reserve an OID so concurrent workers cannot exceed the target count."""
    with state_lock:
        if oid in completed_oids or oid in claimed_oids:
            return False
        if len(completed_oids) + len(claimed_oids) >= TARGET_OID_LIMIT:
            return False

        claimed_oids.add(oid)
        return True


def release_oid(oid: str) -> None:
    with state_lock:
        claimed_oids.discard(oid)


def mark_oid_completed(oid: str) -> int:
    with state_lock:
        claimed_oids.discard(oid)
        completed_oids.add(oid)
        return len(completed_oids)


def get_progress() -> str:
    with state_lock:
        return f"{len(completed_oids)}/{TARGET_OID_LIMIT} OIDs"


def record_failure(
    oid: str,
    measurement_id: Any,
    snr_label: str | None,
    error: Exception | str,
) -> None:
    item = {
        "oid": oid,
        "band": TARGET_BAND,
        "measurement_id": (
            str(measurement_id) if measurement_id is not None else None
        ),
        "snr_label": snr_label,
        "error": str(error),
    }
    with failure_lock:
        failed_items.append(item)


def write_stamp_files(
    stamps: dict[str, Any],
    sample_dir: Path,
    metadata: dict[str, Any],
) -> None:
    """Write the three FITS cutouts and metadata for one detection."""
    stamp_keys = {
        "sci.fits": "cutoutScience",
        "ref.fits": "cutoutTemplate",
        "diff.fits": "cutoutDifference",
    }

    for filename, stamp_key in stamp_keys.items():
        if stamp_key not in stamps or stamps[stamp_key] is None:
            raise ValueError(f"Missing or empty stamp: {stamp_key}")

    sample_dir.mkdir(parents=True, exist_ok=True)

    for filename, stamp_key in stamp_keys.items():
        output_path = sample_dir / filename
        stamps[stamp_key].writeto(str(output_path), overwrite=True)

    info_path = sample_dir / "info.txt"
    with info_path.open("w", encoding="utf-8") as file:
        for key, value in metadata.items():
            file.write(f"{key}: {value}\n")


# =============================================================================
# DOWNLOAD ONE OID
# =============================================================================

def process_one_oid(row: dict[str, Any]) -> dict[str, Any]:
    """Query and download selected detections for one OID in one passband."""
    global checked_oid_count, downloaded_sample_count

    oid = str(row["oid"])
    probability = safe_float(row.get("probability"))
    class_name = row.get("class_name")

    result: dict[str, Any] = {
        "oid": oid,
        "downloaded": 0,
        "existing": 0,
        "skipped": None,
        "failed": 0,
    }

    with state_lock:
        checked_oid_count += 1

    if not reserve_oid(oid):
        result["skipped"] = "already completed, already reserved, or target reached"
        return result

    has_complete_sample = False
    oid_marked_completed = False

    try:
        # Create a client per worker to avoid sharing a client across threads.
        client = Alerce()

        detections = client.query_detections(
            survey="lsst",
            oid=oid,
            format="json",
        )
        time.sleep(SLEEP_SECONDS)

        if detections is None or len(detections) == 0:
            result["skipped"] = "no detections returned"
            return result

        valid_detections: list[dict[str, Any]] = []

        for detection in detections:
            band = str(detection.get("band_name", "")).strip().lower()

            if band != TARGET_BAND:
                continue
            if detection.get("has_stamp") is not True:
                continue
            if detection.get("measurement_id") is None:
                continue
            if safe_float(detection.get("snr")) is None:
                continue

            valid_detections.append(dict(detection))

        selected = select_detections_by_snr(valid_detections)
        if not selected:
            result["skipped"] = f"no valid detections with stamps in {TARGET_BAND}"
            return result

        selected_labels = [label for label, _ in selected]

        for snr_label, detection in selected:
            measurement_id = detection.get("measurement_id")
            sample_name = (
                f"{oid}_{measurement_id}_{TARGET_BAND}_{snr_label}"
            )
            sample_dir = BAND_ROOT / sample_name

            if is_complete_sample(sample_dir):
                has_complete_sample = True
                result["existing"] += 1
                continue

            try:
                stamps = client.get_stamps(
                    survey="lsst",
                    oid=oid,
                    measurement_id=measurement_id,
                )
                time.sleep(SLEEP_SECONDS)

                if not isinstance(stamps, dict):
                    raise TypeError(
                        f"Unexpected get_stamps return type: {type(stamps).__name__}"
                    )

                metadata = {
                    "oid": oid,
                    "probability": probability,
                    "class_name": class_name,
                    "excluded_classes": ",".join(sorted(EXCLUDE_CLASSES)),
                    "band_name": TARGET_BAND,
                    "selected_detection": f"{snr_label}_snr",
                    "available_snr_labels": ",".join(selected_labels),
                    "measurement_id": measurement_id,
                    "mjd": detection.get("mjd"),
                    "snr": detection.get("snr"),
                    "snr_float": detection.get("_snr_float"),
                }

                write_stamp_files(stamps, sample_dir, metadata)

                if not is_complete_sample(sample_dir):
                    raise IOError("The downloaded FITS triplet is incomplete.")

                has_complete_sample = True
                result["downloaded"] += 1

                with state_lock:
                    downloaded_sample_count += 1

            except Exception as error:
                record_failure(oid, measurement_id, snr_label, error)
                result["failed"] += 1
                logger.warning(
                    "Stamp download failed | oid=%s | band=%s | measurement_id=%s | %s",
                    oid,
                    TARGET_BAND,
                    measurement_id,
                    error,
                )

        if has_complete_sample:
            mark_oid_completed(oid)
            oid_marked_completed = True
        else:
            result["skipped"] = "no complete sample was available"

        return result

    except Exception as error:
        record_failure(oid, None, None, error)
        result["failed"] += 1
        logger.exception("OID processing failed: %s", oid)
        return result

    finally:
        # Also handles early returns (e.g. no detections for this OID).
        if not oid_marked_completed:
            release_oid(oid)


# =============================================================================
# MAIN PAGINATION LOOP
# =============================================================================

def save_failure_log() -> None:
    if not failed_items:
        return

    log_path = SAVE_ROOT / FAILURE_LOG_NAME
    with log_path.open("a", encoding="utf-8") as file:
        for item in failed_items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info("Failure records appended to: %s", log_path)


def main() -> None:
    global completed_oids

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    if COUNT_EXISTING_AS_COMPLETED:
        completed_oids = scan_existing_oids()
        logger.info("Found %d existing complete OIDs.", len(completed_oids))

    logger.info("========== LSST download started ==========")
    logger.info("Target band: %s", TARGET_BAND)
    logger.info("Output directory: %s", BAND_ROOT.resolve())
    logger.info("OID target: %d", TARGET_OID_LIMIT)
    logger.info("Probability threshold: > %.3f", PROB_THRESHOLD)
    logger.info("Excluded classes: %s", sorted(EXCLUDE_CLASSES))
    logger.info("Page range: %d-%d", START_PAGE, END_PAGE)
    logger.info("Page size: %d", PAGE_SIZE)
    logger.info("Workers: %d", MAX_WORKERS)
    logger.info("Initial progress: %s", get_progress())

    main_client = Alerce()

    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for page in range(START_PAGE, END_PAGE + 1):
                with state_lock:
                    if len(completed_oids) >= TARGET_OID_LIMIT:
                        logger.info("Target reached. Stopping pagination.")
                        break

                logger.info(
                    "Querying page %d | progress: %s",
                    page,
                    get_progress(),
                )

                try:
                    objects = main_client.query_objects(
                        survey="lsst",
                        page=page,
                        page_size=PAGE_SIZE,
                        format="pandas",
                    )
                except Exception:
                    logger.exception("Object query failed on page %d.", page)
                    continue

                if objects is None or len(objects) == 0:
                    logger.info("No more objects returned. Stopping.")
                    break

                required_columns = {"oid", "class_name", "probability"}
                missing_columns = required_columns.difference(objects.columns)
                if missing_columns:
                    logger.error(
                        "Page %d is missing required columns: %s",
                        page,
                        sorted(missing_columns),
                    )
                    continue

                objects = objects.copy()
                objects["probability"] = objects["probability"].map(safe_float)
                objects["class_lower"] = (
                    objects["class_name"].astype(str).str.lower()
                )

                candidates = objects[
                    objects["probability"].notna()
                    & (objects["probability"] > PROB_THRESHOLD)
                    & (~objects["class_lower"].isin(
                        {name.lower() for name in EXCLUDE_CLASSES}
                    ))
                ]

                logger.info(
                    "Page %d: %d objects passed the selection criteria.",
                    page,
                    len(candidates),
                )

                if candidates.empty:
                    continue

                rows = candidates.drop_duplicates(subset=["oid"]).to_dict(
                    orient="records"
                )

                futures = []
                for row in rows:
                    with state_lock:
                        if len(completed_oids) + len(claimed_oids) >= TARGET_OID_LIMIT:
                            break
                    futures.append(executor.submit(process_one_oid, row))

                for future in as_completed(futures):
                    result = future.result()

                    if result["downloaded"] or result["existing"]:
                        logger.info(
                            "OID %s | downloaded=%d | existing=%d | progress=%s",
                            result["oid"],
                            result["downloaded"],
                            result["existing"],
                            get_progress(),
                        )
                    elif result["skipped"]:
                        logger.debug(
                            "OID %s skipped: %s",
                            result["oid"],
                            result["skipped"],
                        )

                    with state_lock:
                        if len(completed_oids) >= TARGET_OID_LIMIT:
                            break

    except KeyboardInterrupt:
        logger.warning("Download interrupted by user.")

    finally:
        save_failure_log()

        logger.info("========== LSST download finished ==========")
        logger.info("Target band: %s", TARGET_BAND)
        logger.info("Completed OIDs: %s", get_progress())
        logger.info("Checked OIDs: %d", checked_oid_count)
        logger.info("Downloaded samples: %d", downloaded_sample_count)
        logger.info("Failed requests: %d", len(failed_items))
        logger.info("Output directory: %s", BAND_ROOT.resolve())


if __name__ == "__main__":
    main()
