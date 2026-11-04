from pathlib import Path

from embed_cora import generate
from train_cora import main as train


def run():
    data = Path(__file__).parent / "data"
    output = train()
    generate(output, data / "cora_text.jsonl", data / "text_metadata.json")
    return output


if __name__ == "__main__":
    run()
