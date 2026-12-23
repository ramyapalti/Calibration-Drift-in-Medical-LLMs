"""Small helpers for running on Colab: bundle output folders and download them."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def zip_folders(folders, zip_path):
    """Zip every file under each folder (paths kept relative to the working directory)."""
    zip_path = Path(zip_path)
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
        for folder_name in folders:
            folder = Path(folder_name)
            if not folder.exists():
                print("Missing folder:", folder_name)
                continue
            for path in folder.rglob("*"):
                if path.is_file():
                    archive.write(path, arcname=str(path))
    return zip_path


def download(*paths):
    """Trigger browser downloads from a Colab runtime."""
    from google.colab import files
    for p in paths:
        files.download(str(p))
