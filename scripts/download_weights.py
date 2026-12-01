"""Download the files used for text inference and verify the publisher's shard."""

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "thinkingmachines/Inkling-2-Mini"
REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SHARD = "model-00001-of-00001.safetensors"
SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
DEST = Path(__file__).resolve().parents[1] / "release"


def main():
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        hf_hub_download(REPO, name, revision=REV, local_dir=DEST)
    shard = DEST / SHARD
    if not shard.is_file():
        hf_hub_download(REPO, SHARD, revision=REV, local_dir=DEST)
    with shard.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != SHA256:
        raise SystemExit(f"SHA-256 mismatch for {shard}. Move it aside and rerun.")
    print(f"Verified {SHARD} ({actual})")


if __name__ == "__main__":
    main()
