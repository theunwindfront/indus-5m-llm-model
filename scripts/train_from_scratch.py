"""Train a 100% from-scratch Transformer chatbot (custom SentencePiece tokenizer + random weights).

Uses the LlamaForCausalLM architecture purely as a standard tensor layout so the resulting
model can be converted to GGUF and run directly under Ollama.
"""

import argparse
import json
from pathlib import Path
import tempfile

import sentencepiece as spm
import torch
from datasets import Dataset, load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaTokenizer,
    Trainer,
    TrainingArguments,
)


def load_conversations(path: str) -> list[str]:
    texts: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            parts = []
            for msg in row["messages"]:
                role = msg["role"]
                parts.append(f"<|{role}|>\n{msg['content']}\n")
            texts.append("".join(parts))
    return texts


def train_custom_tokenizer(texts: list[str], vocab_size: int, out_dir: Path) -> LlamaTokenizer:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        for t in texts:
            tmp.write(t.replace("\n", " ") + "\n")
        corpus_path = tmp.name

    model_prefix = str(out_dir / "tokenizer")
    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        user_defined_symbols=["<|system|>", "<|user|>", "<|assistant|>"],
    )
    Path(corpus_path).unlink(missing_ok=True)

    tok = LlamaTokenizer(vocab_file=f"{model_prefix}.model")
    tok.pad_token = "<pad>"
    tok.chat_template = (
        "{% for message in messages %}"
        "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
    )
    tok.save_pretrained(str(out_dir))
    return tok, spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a custom Transformer chatbot from scratch")
    parser.add_argument("--data", default="data/train.jsonl", help="Path to JSONL training data")
    parser.add_argument("--hf-dataset", default="", help="Optional Hugging Face dataset ID (e.g. OpenAssistant/oasst1)")
    parser.add_argument("--hf-limit", type=int, default=5000, help="Max rows to load from --hf-dataset")
    parser.add_argument("--output", default="outputs/scratch_model", help="Output directory")
    parser.add_argument("--vocab-size", type=int, default=1600, help="Custom SentencePiece BPE vocabulary size")
    parser.add_argument("--hidden-size", type=int, default=256, help="Transformer hidden dimension")
    parser.add_argument("--layers", type=int, default=6, help="Number of Transformer layers")
    parser.add_argument("--heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--ctx-len", type=int, default=512, help="Max context length")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=8e-4, help="Learning rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = load_conversations(args.data)
    if args.hf_dataset:
        print(f"Streaming up to {args.hf_limit} rows from Hugging Face dataset: {args.hf_dataset}...")
        hf_stream = load_dataset(args.hf_dataset, split="train", streaming=True)
        for i, row in enumerate(hf_stream):
            if i >= args.hf_limit:
                break
            if "messages" in row and isinstance(row["messages"], list):
                parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in row["messages"]]
                texts.append("".join(parts))
            elif "text" in row and isinstance(row["text"], str):
                texts.append(row["text"])
    print(f"Loaded {len(texts)} conversations total")

    print(f"Training custom SentencePiece BPE tokenizer (vocab_size={args.vocab_size})...")
    tokenizer, sp = train_custom_tokenizer(texts, args.vocab_size, out_dir)

    config = LlamaConfig(
        vocab_size=sp.get_piece_size(),
        hidden_size=args.hidden_size,
        intermediate_size=args.hidden_size * 3,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.heads,
        max_position_embeddings=args.ctx_len,
        bos_token_id=sp.bos_id(),
        eos_token_id=sp.eos_id(),
        pad_token_id=sp.pad_id(),
    )

    model = LlamaForCausalLM(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized from-scratch model: {total_params / 1e6:.2f}M parameters (0% 3rd-party weights)")

    encodings = []
    for t in texts:
        ids = [sp.bos_id()] + sp.encode(t)[: args.ctx_len - 2] + [sp.eos_id()]
        encodings.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    dataset = Dataset.from_list(encodings)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    has_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        warmup_steps=15,
        logging_steps=20,
        save_strategy="no",
        use_cpu=not has_cuda,
        fp16=has_cuda,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()

    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    print(f"From-scratch model saved to {out_dir}")


if __name__ == "__main__":
    main()
