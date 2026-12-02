"""Download BTS monthly flight archives for October 2025–September 2026."""

from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PERIODS = (
    [(2025, month) for month in range(10, 13)]  # October - December 2025
    + [(2026, month) for month in range(1, 10)]  # January - September 2026
)

BASE_URL = "https://transtats.bts.gov/PREZIP/"


def validate_archive(path):
    """Verify ZIP integrity and require exactly one CSV. Will not download an incorrect file."""
    if not is_zipfile(path):
        raise ValueError(f"Not a ZIP archive: {path.name}")

    with ZipFile(path) as archive:
        csv_names = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_names) != 1:
            raise ValueError(
                f"Expected one CSV in {path.name}; found {len(csv_names)}"
            )

        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt archive member: {bad_member}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for year, month in PERIODS:
        filename = (
            "On_Time_Reporting_Carrier_On_Time_Performance_"
            f"1987_present_{year}_{month}.zip"
        )
        destination = RAW_DIR / filename

        if destination.exists():
            validate_archive(destination)
            print(f"Already present and valid: {year}-{month:02d}")
            continue

        # A partial download never replaces the final ZIP.
        temporary = destination.with_suffix(".zip.part")

        print(f"Downloading {year}-{month:02d}...", flush=True)

        try:
            with urlopen(BASE_URL + filename, timeout=60) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)

            validate_archive(temporary)
            temporary.replace(destination)

        except Exception:
            temporary.unlink(missing_ok=True)
            raise

        size_mb = destination.stat().st_size / 1_000_000
        print(f"Saved {destination.name} ({size_mb:.1f} MB)")

    print("All 12 monthly archives are available.")


if __name__ == "__main__":
    main()