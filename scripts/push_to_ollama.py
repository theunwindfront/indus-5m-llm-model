"""Upload a local GGUF file to Ollama via its HTTP API and create the model."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a GGUF model in Ollama over HTTP")
    parser.add_argument("--gguf", default="exports/indus-5m.gguf")
    parser.add_argument("--name", default="indus-5m")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()

    gguf_path = Path(args.gguf)
    digest = f"sha256:{sha256_file(gguf_path)}"
    base = args.url.rstrip("/")

    print(f"Checking/uploading {gguf_path} ({digest}) to {base}...")
    head_req = urllib.request.Request(f"{base}/api/blobs/{digest}", method="HEAD")
    blob_exists = False
    try:
        with urllib.request.urlopen(head_req, timeout=30) as resp:
            blob_exists = resp.status == 200
    except Exception:
        blob_exists = False

    if blob_exists:
        print("Blob already exists in Ollama.")
    else:
        req = urllib.request.Request(
            f"{base}/api/blobs/{digest}",
            data=gguf_path.read_bytes(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            print(f"Blob upload status: {resp.status}")

    payload = json.dumps({
        "model": args.name,
        "files": {gguf_path.name: digest},
        "parameters": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.2,
            "num_ctx": 512,
            "stop": ["<|user|>", "<|system|>", "<|assistant|>", "</s>"],
        },
        "system": (
            "You are Indus, a thoughtful, human-like conversational assistant. "
            "Think carefully before answering, offer practical suggestions, and encourage consistent hard work."
        ),
        "stream": False,
    }).encode("utf-8")

    create_req = urllib.request.Request(
        f"{base}/api/create",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(create_req, timeout=120) as resp:
        print("Create response:", resp.read().decode("utf-8"))


if __name__ == "__main__":
    main()
