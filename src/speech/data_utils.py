"""
Data preprocessing utilities for TTS training.

This module provides utilities to:
1. Validate and prepare the LJSpeech dataset
2. Convert custom audio datasets to TTS format
3. Generate metadata CSV files
4. Compute dataset statistics
"""

import argparse
from pathlib import Path
import json
import csv
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


def validate_ljspeech(dataset_dir):
    """
    Validate LJSpeech dataset structure and integrity.
    
    Args:
        dataset_dir: Path to LJSpeech-1.1 directory
        
    Returns:
        Dict with validation results
    """
    dataset_path = Path(dataset_dir)
    
    print(f"\n📊 Validating LJSpeech dataset: {dataset_path}")
    print("=" * 70)
    
    results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'stats': {}
    }
    
    # Check metadata.csv
    metadata_file = dataset_path / "metadata.csv"
    if not metadata_file.exists():
        results['valid'] = False
        results['errors'].append("metadata.csv not found")
        print("❌ metadata.csv not found")
        return results
    
    print("✓ metadata.csv found")
    
    # Check wavs directory
    wavs_dir = dataset_path / "wavs"
    if not wavs_dir.exists():
        results['valid'] = False
        results['errors'].append("wavs directory not found")
        print("❌ wavs directory not found")
        return results
    
    print("✓ wavs directory found")
    
    # Read metadata
    num_files = 0
    total_duration = 0
    sample_rates = set()
    durations = []
    
    with open(metadata_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='|')
        for row in reader:
            if len(row) < 2:
                results['warnings'].append(f"Invalid row: {row}")
                continue
            
            filename = row[0]
            text = row[1] if len(row) >= 2 else ""
            
            wav_file = wavs_dir / f"{filename}.wav"
            
            if not wav_file.exists():
                results['errors'].append(f"Missing audio file: {filename}.wav")
                continue
            
            # Load audio info
            try:
                y, sr = librosa.load(wav_file, sr=None)
                duration = len(y) / sr
                total_duration += duration
                durations.append(duration)
                sample_rates.add(sr)
                num_files += 1
            except Exception as e:
                results['errors'].append(f"Error reading {filename}.wav: {str(e)}")
    
    # Stats
    results['stats'] = {
        'num_files': num_files,
        'total_duration_hours': total_duration / 3600,
        'average_duration_sec': np.mean(durations) if durations else 0,
        'min_duration_sec': np.min(durations) if durations else 0,
        'max_duration_sec': np.max(durations) if durations else 0,
        'sample_rates': list(sample_rates)
    }
    
    # Print results
    print(f"\n📈 Dataset Statistics:")
    print(f"   Files: {num_files}")
    print(f"   Total duration: {results['stats']['total_duration_hours']:.1f} hours")
    print(f"   Average duration: {results['stats']['average_duration_sec']:.1f} sec")
    print(f"   Duration range: {results['stats']['min_duration_sec']:.1f}-{results['stats']['max_duration_sec']:.1f} sec")
    print(f"   Sample rates: {results['stats']['sample_rates']}")
    
    if results['errors']:
        print(f"\n❌ Errors ({len(results['errors'])}):")
        for err in results['errors'][:5]:
            print(f"   - {err}")
        if len(results['errors']) > 5:
            print(f"   ... and {len(results['errors']) - 5} more")
    
    if results['warnings']:
        print(f"\n⚠️  Warnings ({len(results['warnings'])}):")
        for warn in results['warnings'][:5]:
            print(f"   - {warn}")
        if len(results['warnings']) > 5:
            print(f"   ... and {len(results['warnings']) - 5} more")
    
    if results['valid'] and not results['errors']:
        print("\n✅ Dataset validation successful!")
    else:
        print("\n⚠️  Dataset has issues - training may fail")
        results['valid'] = False
    
    return results


def compute_dataset_stats(dataset_dir, output_file=None):
    """
    Compute detailed statistics for the dataset.
    
    Args:
        dataset_dir: Path to LJSpeech-1.1 directory
        output_file: Optional file to save stats JSON
    """
    dataset_path = Path(dataset_dir)
    metadata_file = dataset_path / "metadata.csv"
    wavs_dir = dataset_path / "wavs"
    
    print(f"\n📊 Computing detailed dataset statistics...")
    
    stats = {
        'total_files': 0,
        'total_duration_sec': 0,
        'audio_stats': {
            'min_duration': float('inf'),
            'max_duration': 0,
            'avg_duration': 0,
            'std_duration': 0
        },
        'text_stats': {
            'min_length': float('inf'),
            'max_length': 0,
            'avg_length': 0,
            'std_length': 0
        },
        'sample_rates': {},
        'text_lengths': []
    }
    
    durations = []
    text_lengths = []
    
    with open(metadata_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='|')
        
        for row in tqdm(reader, desc="Analyzing dataset"):
            if len(row) < 2:
                continue
            
            filename = row[0]
            text = row[1] if len(row) >= 2 else ""
            
            wav_file = wavs_dir / f"{filename}.wav"
            
            if not wav_file.exists():
                continue
            
            try:
                y, sr = librosa.load(wav_file, sr=None)
                duration = len(y) / sr
                
                durations.append(duration)
                stats['total_duration_sec'] += duration
                stats['total_files'] += 1
                
                # Track sample rates
                sr_key = str(sr)
                stats['sample_rates'][sr_key] = stats['sample_rates'].get(sr_key, 0) + 1
                
                # Text stats
                text_len = len(text)
                text_lengths.append(text_len)
                
            except Exception:
                continue
    
    # Compute aggregate stats
    if durations:
        stats['audio_stats']['min_duration'] = np.min(durations)
        stats['audio_stats']['max_duration'] = np.max(durations)
        stats['audio_stats']['avg_duration'] = np.mean(durations)
        stats['audio_stats']['std_duration'] = np.std(durations)
    
    if text_lengths:
        stats['text_stats']['min_length'] = np.min(text_lengths)
        stats['text_stats']['max_length'] = np.max(text_lengths)
        stats['text_stats']['avg_length'] = np.mean(text_lengths)
        stats['text_stats']['std_length'] = np.std(text_lengths)
    
    # Print results
    print(f"\n📈 Dataset Statistics:")
    print(f"   Total files: {stats['total_files']}")
    print(f"   Total duration: {stats['total_duration_sec']/3600:.1f} hours")
    print(f"\n   Duration (sec):")
    print(f"     - Min: {stats['audio_stats']['min_duration']:.2f}")
    print(f"     - Max: {stats['audio_stats']['max_duration']:.2f}")
    print(f"     - Avg: {stats['audio_stats']['avg_duration']:.2f}")
    print(f"     - Std: {stats['audio_stats']['std_duration']:.2f}")
    print(f"\n   Text length (chars):")
    print(f"     - Min: {stats['text_stats']['min_length']}")
    print(f"     - Max: {stats['text_stats']['max_length']}")
    print(f"     - Avg: {stats['text_stats']['avg_length']:.0f}")
    print(f"     - Std: {stats['text_stats']['std_length']:.1f}")
    print(f"\n   Sample rates:")
    for sr, count in sorted(stats['sample_rates'].items()):
        print(f"     - {sr} Hz: {count} files")
    
    # Save to file if requested
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"\n✓ Stats saved to: {output_path}")
    
    return stats


def main():
    """Main function for data preprocessing."""
    parser = argparse.ArgumentParser(description='Preprocess and validate TTS datasets')
    parser.add_argument('--dataset_dir', type=str, required=True,
                       help='Path to dataset (LJSpeech-1.1 format)')
    parser.add_argument('--validate', action='store_true',
                       help='Validate dataset structure and integrity')
    parser.add_argument('--stats', action='store_true',
                       help='Compute detailed dataset statistics')
    parser.add_argument('--output_stats', type=str, default=None,
                       help='Save statistics to JSON file')
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset_dir)
    if not dataset_path.exists():
        print(f"❌ Error: Dataset directory not found: {args.dataset_dir}")
        return
    
    if args.validate:
        results = validate_ljspeech(args.dataset_dir)
        
        if not results['valid']:
            sys.exit(1)
    
    if args.stats:
        compute_dataset_stats(args.dataset_dir, args.output_stats)
    
    if not args.validate and not args.stats:
        print("No operation specified. Use --validate or --stats")
        parser.print_help()


if __name__ == "__main__":
    main()
