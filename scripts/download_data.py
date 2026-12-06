"""Download the inputs for the experiment.

1. The ChIP-seq datasets from Tang et al. (2025), Zenodo record 8279715 (files
   hosted under record 13836032). Only the 10 GM12878 transcription-factor files
   in data/chip/ (CTCF plus 9 others, about 80 MB) are kept.
2. The JASPAR motif for each of the 10 TFs (see JASPAR_IDS).

Usage:
    python scripts/download_data.py            # download everything missing
    python scripts/download_data.py --keep-archive
"""

import argparse
import hashlib
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ZENODO_URL = "https://zenodo.org/api/records/13836032/files/data.tar.gz/content"
ZENODO_MD5 = "d638cc27d988f2fbdb94851262e22ccd"
ZENODO_SIZE = 486_392_602
CHIP_TFS = ["ATF2", "Arid3", "BACH1", "CTCF", "ELK1", "GABPA", "MAX", "REST", "SRF", "ZNF24"]

JASPAR_URL = "https://jaspar.elixir.no/api/v1/matrix/{}.jaspar"
# Latest human JASPAR CORE motif per TF; Arid3 has no human matrix, so the mouse Arid3a one is used.
# MA0139.1 is the older, longer (19 bp) CTCF matrix, kept for comparison.
JASPAR_IDS = ["MA0139.1", "MA0139.2", "MA1632.2", "MA0151.1", "MA1633.2", "MA0028.3",
              "MA0062.4", "MA0058.4", "MA0138.3", "MA0083.3", "MA1124.1"]


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size=None, retries=20):
    """Stream url to dest, printing progress every 50 MB.

    Zenodo often drops long connections without an error, so when the expected
    size is known the download resumes from where it stopped with HTTP Range
    requests until the file is complete.
    """
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries + 1):
        done = tmp.stat().st_size if tmp.exists() and size else 0
        request = urllib.request.Request(url)
        if done:
            request.add_header("Range", f"bytes={done}-")
            print(f"  resuming at {done / 1e6:.0f} MB")
        next_report = (done // (50 << 20) + 1) * (50 << 20)
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                if done and resp.status != 206:
                    # The server ignored the Range header and is sending the whole file:
                    # start over instead of appending it to the partial download.
                    print(f"  server returned {resp.status}, not 206; restarting from 0")
                    done, next_report = 0, 50 << 20
                with open(tmp, "ab" if done else "wb") as out:
                    while block := resp.read(1 << 20):
                        out.write(block)
                        done += len(block)
                        if done >= next_report:
                            print(f"  {done / 1e6:.0f} MB")
                            next_report += 50 << 20
        except OSError as err:
            print(f"  connection error: {err}")
        if size is None or done == size:
            tmp.replace(dest)
            return
        time.sleep(min(5 * (attempt + 1), 60))
    raise RuntimeError(f"download incomplete after {retries} retries: {done} of {size} bytes")


def get_chip(keep_archive):
    missing = [tf for tf in CHIP_TFS if not (RAW / f"{tf}_200.h5").exists()]
    if not missing:
        print("All ChIP-seq files already present, skipping")
        return
    archive = RAW / "tang2025_data.tar.gz"
    if not archive.exists() or archive.stat().st_size != ZENODO_SIZE:
        print(f"Downloading Tang et al. data archive ({ZENODO_SIZE / 1e6:.0f} MB)...")
        download(ZENODO_URL, archive, size=ZENODO_SIZE)
    print("Verifying checksum...")
    digest = md5sum(archive)
    if digest != ZENODO_MD5:
        raise RuntimeError(f"MD5 mismatch: got {digest}, expected {ZENODO_MD5}")
    with tarfile.open(archive, "r:gz") as tar:
        for tf in missing:
            target = RAW / f"{tf}_200.h5"
            with tar.extractfile(tar.getmember(f"./data/chip/{tf}_200.h5")) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"Saved {target}")
    if not keep_archive:
        archive.unlink()


def get_jaspar():
    for motif_id in JASPAR_IDS:
        target = RAW / f"{motif_id}.jaspar"
        if target.exists():
            print(f"{target.name} already present, skipping")
            continue
        download(JASPAR_URL.format(motif_id), target)
        print(f"Saved {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep-archive", action="store_true",
                        help="keep the 486 MB Zenodo archive after extracting")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    # Two runs appending to the same partial file corrupt it, so allow only one.
    lock = RAW / "download.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Another download is already running (delete {lock} if it is not).")
    try:
        get_jaspar()
        get_chip(args.keep_archive)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
