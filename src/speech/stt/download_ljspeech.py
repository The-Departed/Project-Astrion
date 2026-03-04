"""Download LJSpeech-1.1 dataset from official source."""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path
from urllib.request import urlopen

def download_ljspeech(output_dir: str | Path = "data") -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    url = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
    tar_path = output_dir / "LJSpeech-1.1.tar.bz2"
    extract_path = output_dir / "LJSpeech-1.1"
    
    if extract_path.exists():
        print(f"✓ LJSpeech already exists at {extract_path}")
        return extract_path
    
    print(f"Downloading LJSpeech-1.1 (~2.6 GB)...")
    print(f"URL: {url}")
    
    with urlopen(url) as response:
        total_size = int(response.headers.get("content-length", 0))
        print(f"Total size: {total_size / 1e9:.2f} GB")
        
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB
        with tar_path.open("wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                pct = 100.0 * downloaded / total_size if total_size > 0 else 0
                print(f"\r  Downloaded: {downloaded / 1e9:.2f} GB / {total_size / 1e9:.2f} GB ({pct:.1f}%)", end="")
    
    print("\n✓ Download complete! Extracting...")
    with tarfile.open(tar_path, "r:bz2") as tar:
        tar.extractall(path=output_dir)
    
    print(f"✓ Extraction complete! Data at: {extract_path}")
    tar_path.unlink()
    return extract_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LJSpeech-1.1 dataset")
    parser.add_argument("--output_dir", default="data", help="Output directory for dataset")
    args = parser.parse_args()
    download_ljspeech(args.output_dir)


if __name__ == "__main__":
    main()
