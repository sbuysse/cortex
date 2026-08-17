#!/usr/bin/env python3
"""Export all-MiniLM-L6-v2 to TorchScript for the Rust text encoder.

Deliberately the same checkpoint mem0 uses by default. Giving both systems the
identical encoder is what makes a retrieval comparison mean anything: whatever
difference remains is attributable to what each builds on top of the embeddings,
not to one of them having a better sentence model.

Output layout matches `brain-inference::TextEncoder::load`:

    <out>/minilm_ts.pt
    <out>/tokenizer/tokenizer.json

Usage:
    python export_minilm_ts.py <output_dir>
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class MeanPooledEncoder(torch.nn.Module):
    """Transformer + attention-masked mean pooling + L2 normalisation.

    This is exactly what sentence-transformers does for this checkpoint. Doing
    the pooling inside the traced graph keeps the Rust side to a single
    `forward_ts([ids, mask])` call and removes any chance of the two
    implementations pooling differently.
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        tokens = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(tokens.dtype)
        summed = (tokens * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean = summed / counts
        return torch.nn.functional.normalize(mean, p=2.0, dim=1)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "models/minilm")
    (out / "tokenizer").mkdir(parents=True, exist_ok=True)

    print(f"loading {MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    backbone = AutoModel.from_pretrained(MODEL).eval()

    module = MeanPooledEncoder(backbone).eval()

    sample = tokenizer(
        ["a sentence to trace the graph with"],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    ids, mask = sample["input_ids"], sample["attention_mask"]

    with torch.no_grad():
        traced = torch.jit.trace(module, (ids, mask), strict=False)
        traced = torch.jit.freeze(traced)

    model_path = out / "minilm_ts.pt"
    traced.save(str(model_path))
    print(f"wrote {model_path}")

    tok_path = out / "tokenizer" / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(tok_path))
    print(f"wrote {tok_path}")

    # Verify the traced graph reproduces the eager model, so a silent tracing
    # failure cannot masquerade as poor retrieval quality later.
    with torch.no_grad():
        reloaded = torch.jit.load(str(model_path))
        a = module(ids, mask)
        b = reloaded(ids, mask)
        drift = (a - b).abs().max().item()
    print(f"max drift traced vs eager: {drift:.2e}")
    if drift > 1e-4:
        print("ERROR: traced model does not match eager model", file=sys.stderr)
        sys.exit(1)

    meta = {"model": MODEL, "dim": int(a.shape[-1]), "max_len": 128}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"ok — dim={meta['dim']}")


if __name__ == "__main__":
    main()
