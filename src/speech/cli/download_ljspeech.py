"""Download and extract the real LJSpeech-1.1 dataset."""

from pathlib import Path
import tarfile
import urllib.request


DATASET_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"


def _download_with_progress(url: str, out_file: Path):
    def reporthook(block_num, block_size, total_size):
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        percent = min(downloaded * 100 / total_size, 100)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\rDownloading: {percent:6.2f}% ({mb_downloaded:8.1f} / {mb_total:8.1f} MB)", end="")

    urllib.request.urlretrieve(url, str(out_file), reporthook=reporthook)
    print("\nDownload complete")


def download_ljspeech(output_dir=".", force=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_path = output_dir / "LJSpeech-1.1.tar.bz2"
    dataset_dir = output_dir / "LJSpeech-1.1"

    existing_wavs = len(list((dataset_dir / "wavs").glob("*.wav"))) if (dataset_dir / "wavs").exists() else 0
    if not force and (dataset_dir / "metadata.csv").exists() and existing_wavs >= 12000:
        print(f"✓ Dataset already exists: {dataset_dir.resolve()}")
        print(f"✓ WAV files found: {existing_wavs}")
        return str(dataset_dir.resolve())

    if existing_wavs > 0 and existing_wavs < 12000:
        print(f"Found incomplete/non-real dataset ({existing_wavs} wavs). Replacing with real LJSpeech...")

    print("Downloading real LJSpeech-1.1 dataset...")
    print(f"URL: {DATASET_URL}")
    print(f"Target archive: {archive_path.resolve()}")

    _download_with_progress(DATASET_URL, archive_path)

    print("Extracting archive...")
    with tarfile.open(archive_path, "r:bz2") as tar:
        tar.extractall(path=output_dir)
    print("Extraction complete")

    if archive_path.exists():
        archive_path.unlink()

    wav_count = len(list((dataset_dir / "wavs").glob("*.wav"))) if (dataset_dir / "wavs").exists() else 0
    print(f"✓ Dataset ready: {dataset_dir.resolve()}")
    print(f"✓ WAV files found: {wav_count}")
    return str(dataset_dir.resolve())


if __name__ == "__main__":
    print("Preparing real LJSpeech-1.1 dataset")
    print("=" * 70)
    path = download_ljspeech()
    print(f"\nDataset path: {path}")
