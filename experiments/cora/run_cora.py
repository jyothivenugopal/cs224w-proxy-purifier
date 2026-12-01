"""Run the GCN baseline and generate aligned teacher embeddings."""
import argparse
from pathlib import Path

from embed_cora import generate
from train_cora import CONFIG, run as train


def run(data_dir=None, output_dir="runs", config=None, device="cpu", batch_size=32):
    data = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parents[2] / "data"
    output = train(data, output_dir, config, device)
    generate(output, data / "cora_text.jsonl", data / "text_metadata.json",
             batch_size=batch_size, device=device)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--max-epochs", type=int, default=CONFIG["max_epochs"])
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    return run(args.data_dir, args.output_dir,
               {"seed": args.seed, "max_epochs": args.max_epochs}, args.device, args.batch_size)


if __name__ == "__main__":
    main()
