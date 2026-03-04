from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

try:
    from .dataset import LJSpeechSTTDataset, stt_collate_fn
    from .model import CTCSTTModel, build_ctc_loss
    from .utils import CharTokenizer, STTConfig, collapse_ctc_predictions, set_seed
except ImportError:
    from dataset import LJSpeechSTTDataset, stt_collate_fn
    from model import CTCSTTModel, build_ctc_loss
    from utils import CharTokenizer, STTConfig, collapse_ctc_predictions, set_seed


def decode_batch_sample(log_probs: torch.Tensor, tokenizer: CharTokenizer) -> str:
    pred_ids = torch.argmax(log_probs[:, 0, :], dim=-1).tolist()
    collapsed = collapse_ctc_predictions(pred_ids, blank_id=tokenizer.blank_id)
    return tokenizer.decode(collapsed)


def run_validation(
    model: CTCSTTModel,
    loader: DataLoader,
    criterion: torch.nn.CTCLoss,
    device: torch.device,
    tokenizer: CharTokenizer,
) -> tuple[float, str]:
    model.eval()
    total_loss = 0.0
    sample_decoded = ""

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            mel = batch["mel"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            log_probs, output_lengths = model(mel, input_lengths)
            loss = criterion(log_probs, targets, output_lengths, target_lengths)
            total_loss += loss.item()

            if idx == 0:
                sample_decoded = decode_batch_sample(log_probs, tokenizer)

    return total_loss / max(1, len(loader)), sample_decoded


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("GPU/CUDA is not available. This training requires GPU.")
    
    device = torch.device("cuda")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    config = STTConfig()
    tokenizer = CharTokenizer(config=config)
    dataset = LJSpeechSTTDataset(args.data_dir, tokenizer=tokenizer, config=config)

    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=stt_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=stt_collate_fn,
    )

    model = CTCSTTModel(
        n_mels=config.n_mels,
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    ).to(device)

    criterion = build_ctc_loss(blank_token_id=tokenizer.blank_id)
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    output_path = Path(args.output)
    start_epoch = 1

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_loss = float(checkpoint.get("val_loss", best_val_loss))
        print(f"Resuming from checkpoint: {resume_path}")
        print(f"Start epoch: {start_epoch}, best val_loss: {best_val_loss:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in progress:
            mel = batch["mel"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            optimizer.zero_grad(set_to_none=True)
            log_probs, output_lengths = model(mel, input_lengths)
            loss = criterion(log_probs, targets, output_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(1, len(train_loader))
        val_loss, sample_decoded = run_validation(model, val_loader, criterion, device, tokenizer)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        print(f"Example decoded output: {sample_decoded}")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "tokenizer": tokenizer.to_dict(),
            "config": {
                "sample_rate": config.sample_rate,
                "n_fft": config.n_fft,
                "hop_length": config.hop_length,
                "n_mels": config.n_mels,
                "blank_token": config.blank_token,
                "pad_token": config.pad_token,
            },
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
        }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_path)
            print(f"Saved best checkpoint to {output_path}")

    print("Training complete")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train CTC-based STT model from scratch on LJSpeech")
    parser.add_argument("--data_dir", required=True, help="Path to LJSpeech-1.1")
    default_output = Path(__file__).resolve().parent / "stt_model.pt"
    parser.add_argument("--output", default=str(default_output), help="Checkpoint output path")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs (20-30 recommended)")
    parser.add_argument("--batch_size", type=int, default=12, help="Batch size (12 recommended for RTX 4050)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--val_split", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
