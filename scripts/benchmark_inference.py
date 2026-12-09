# scripts/benchmark_inference.py
import argparse
import json
import os
import platform
import time
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

from inference.pipeline import ThaiNLPModel
from model.encoder import ModelConfig


def count_parameters(model: ThaiNLPModel) -> Dict[str, Any]:
    """Return total and trainable parameter counts broken down by component."""

    def _counts(module: torch.nn.Module) -> Dict[str, int]:
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    breakdown = {
        "encoder_embedding": _counts(model.encoder.embedding),
        "encoder_blocks": _counts(model.encoder.blocks),
        "encoder_norm": _counts(model.encoder.norm),
        "encoder_total": _counts(model.encoder),
        "ner_head": _counts(model.ner_head),
        "sentiment_head": _counts(model.sentiment_head),
        "qa_head": _counts(model.qa_head),
        "total": _counts(model),
    }
    return breakdown


def _joint_span_decode(start_logits: torch.Tensor, end_logits: torch.Tensor, context_start: int, seq_len: int) -> None:
    """Mirror the constrained joint span search performed in ThaiNLPPipeline._predict_qa."""
    max_answer_len = 30
    best_score = float("-inf")
    s_vals = start_logits[0]
    e_vals = end_logits[0]
    for s in range(context_start, seq_len):
        for e in range(s, min(s + max_answer_len, seq_len)):
            score = s_vals[s].item() + e_vals[e].item()
            if score > best_score:
                best_score = score


def benchmark_latency(
    model: ThaiNLPModel,
    device: torch.device,
    vocab_size: int,
    warmup: int = 10,
    runs: int = 100,
) -> Dict[str, Dict[str, float]]:
    """Measure single-sample forward (+ QA span decode) latency in milliseconds."""
    model.eval()
    benchmarks: Dict[str, Dict[str, float]] = {}

    scenarios = [
        ("ner_seq64", "ner", 64),
        ("ner_seq128", "ner", 128),
        ("sentiment_seq64", "sentiment", 64),
        ("sentiment_seq128", "sentiment", 128),
        ("qa_seq256", "qa", 256),
    ]

    with torch.no_grad():
        for name, task, seq_len in scenarios:
            input_ids = torch.randint(4, vocab_size, (1, seq_len), dtype=torch.long, device=device)
            attention_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
            context_start = 16

            def _step():
                hidden, _ = model.encoder(input_ids, attention_mask)
                if task == "ner":
                    _ = model.ner_head(hidden)
                elif task == "sentiment":
                    _ = model.sentiment_head(hidden, attention_mask)
                elif task == "qa":
                    s_logits, e_logits = model.qa_head(hidden, context_start=context_start)
                    _joint_span_decode(s_logits, e_logits, context_start, seq_len)

            for _ in range(warmup):
                _step()

            latencies_ms: List[float] = []
            for _ in range(runs):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                latencies_ms.append((t1 - t0) * 1000.0)

            arr = np.array(latencies_ms, dtype=np.float64)
            benchmarks[name] = {
                "seq_len": seq_len,
                "runs": runs,
                "mean_ms": round(float(arr.mean()), 2),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(arr.min()), 2),
                "max_ms": round(float(arr.max()), 2),
            }

    return benchmarks


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Thai NLP Toolkit parameter counts & inference latency")
    parser.add_argument("--model_dir", default=None, help="Directory with config.yaml and checkpoint folder")
    parser.add_argument("--checkpoint_name", default="checkpoint_best", help="Checkpoint subfolder name")
    parser.add_argument("--config", default="configs/base_config.yaml", help="Fallback config if --model_dir is omitted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.model_dir:
        config_path = os.path.join(args.model_dir, "config.yaml")
        with open(config_path, encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        model_cfg = ModelConfig(**raw_cfg["model"])
        model = ThaiNLPModel(model_cfg)
        ckpt_path = os.path.join(args.model_dir, args.checkpoint_name, "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
    else:
        with open(args.config, encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        model_cfg = ModelConfig(**raw_cfg["model"])
        model = ThaiNLPModel(model_cfg)

    model.to(device)
    model.eval()

    params = count_parameters(model)
    latency = benchmark_latency(
        model=model,
        device=device,
        vocab_size=model_cfg.vocab_size,
        warmup=args.warmup,
        runs=args.runs,
    )

    result = {
        "hardware": {
            "device": str(device),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
        },
        "model_config": {
            "vocab_size": model_cfg.vocab_size,
            "d_model": model_cfg.d_model,
            "num_heads": model_cfg.num_heads,
            "num_layers": model_cfg.num_layers,
            "d_ff": model_cfg.d_ff,
            "max_seq_len": model_cfg.max_seq_len,
        },
        "parameters": params,
        "latency_ms": latency,
    }

    print(json.dumps(result, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
