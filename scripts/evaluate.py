# scripts/evaluate.py
import argparse
import json
import logging
import os

import torch
from torch.utils.data import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Thai NLP Toolkit model"
    )
    parser.add_argument("--model_dir", required=True,
                        help="directory ที่มี checkpoint_best/, tokenizer/, config.yaml")
    parser.add_argument("--task",   default="all",
                        choices=["ner","sentiment","qa","all"])
    parser.add_argument("--data_dir", default="./data/raw")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None,
                        help="บันทึกผล metrics เป็น JSON (optional)")
    parser.add_argument("--checkpoint_name", default="checkpoint_best",
                        help="ชื่อโฟลเดอร์ checkpoint (เช่น checkpoint_best, checkpoint_final)")
    parser.add_argument("--save_errors", type=int, default=0,
                        help="จำนวน error examples สูงสุดต่อ task ที่บันทึกลง JSON (0 = ไม่บันทึก)")
    return parser.parse_args()


def evaluate_ner(pipeline, data_dir, tokenizer, save_errors: int = 0):
    from data.collator import MultiTaskDataCollator
    from data.datasets import NERDataset
    from evaluation.metrics import _extract_entities, compute_ner_metrics
    from model.heads.ner_head import NER_ID2LABEL

    test_path = os.path.join(data_dir, "ner_test.jsonl")
    if not os.path.exists(test_path):
        log.warning(f"ไม่พบ {test_path}")
        return {}, []

    dataset = NERDataset(test_path, tokenizer, max_length=512)
    loader  = DataLoader(dataset, batch_size=32,
                         collate_fn=MultiTaskDataCollator(tokenizer),
                         shuffle=False)

    all_preds, all_refs = [], []
    error_samples = []
    global_idx = 0

    pipeline.model.eval()
    with torch.no_grad():
        for batch in loader:
            ids    = batch["input_ids"].to(pipeline.device)
            mask   = batch["attention_mask"].to(pipeline.device)
            labels = batch["ner_labels"]                      # (B, T)

            hidden, _ = pipeline.model.encoder(ids, mask)
            logits    = pipeline.model.ner_head(hidden)      # (B, T, C)
            preds     = logits.argmax(dim=-1).cpu()          # (B, T)

            for pred_row, label_row in zip(preds, labels):
                pred_tags, ref_tags = [], []
                for p, lbl in zip(pred_row.tolist(), label_row.tolist()):
                    if lbl == -100:   # padding / non-first subword
                        continue
                    pred_tags.append(NER_ID2LABEL.get(p, "O"))
                    ref_tags.append(NER_ID2LABEL.get(lbl, "O"))
                all_preds.append(pred_tags)
                all_refs.append(ref_tags)

                if save_errors > 0 and len(error_samples) < save_errors:
                    pred_ents = _extract_entities(pred_tags)
                    ref_ents = _extract_entities(ref_tags)
                    if pred_ents != ref_ents and ref_ents:
                        ex = dataset.examples[global_idx]
                        kept_tokens = [
                            tok for tok in ex["tokens"]
                            if tokenizer.sp.encode(tok, out_type=int)
                        ][:len(ref_tags)]
                        error_samples.append({
                            "text": "".join(kept_tokens),
                            "gold_entities": [
                                {"entity": "".join(kept_tokens[s:e + 1]), "type": t}
                                for t, s, e in sorted(ref_ents, key=lambda x: x[1])
                            ],
                            "pred_entities": [
                                {"entity": "".join(kept_tokens[s:e + 1]), "type": t}
                                for t, s, e in sorted(pred_ents, key=lambda x: x[1])
                            ],
                        })
                global_idx += 1

    metrics = compute_ner_metrics(all_preds, all_refs)
    log.info(f"NER  — F1: {metrics['ner_f1']:.4f} | "
             f"P: {metrics['ner_precision']:.4f} | "
             f"R: {metrics['ner_recall']:.4f}")
    return metrics, error_samples


def evaluate_sentiment(pipeline, data_dir, tokenizer, save_errors: int = 0):
    from data.collator import MultiTaskDataCollator
    from data.datasets import SentimentDataset
    from evaluation.metrics import compute_sentiment_metrics
    from inference.pipeline import SENTIMENT_ID2LABEL

    test_path = os.path.join(data_dir, "sent_test.tsv")
    if not os.path.exists(test_path):
        log.warning(f"ไม่พบ {test_path}")
        return {}, []

    dataset = SentimentDataset(test_path, tokenizer, max_length=512)
    loader  = DataLoader(dataset, batch_size=64,
                         collate_fn=MultiTaskDataCollator(tokenizer),
                         shuffle=False)

    all_preds, all_refs = [], []
    error_samples = []
    global_idx = 0

    pipeline.model.eval()
    with torch.no_grad():
        for batch in loader:
            ids    = batch["input_ids"].to(pipeline.device)
            mask   = batch["attention_mask"].to(pipeline.device)
            labels = batch["sentiment_labels"]

            hidden, _ = pipeline.model.encoder(ids, mask)
            logits    = pipeline.model.sentiment_head(hidden, mask)
            probs     = logits.softmax(dim=-1).cpu()
            preds     = logits.argmax(dim=-1).cpu()

            for p, lbl, prob_row in zip(preds.tolist(), labels.tolist(), probs.tolist()):
                all_preds.append(p)
                all_refs.append(lbl)
                if save_errors > 0 and len(error_samples) < save_errors and p != lbl:
                    ex = dataset.examples[global_idx]
                    error_samples.append({
                        "text": ex["text"],
                        "gold_label": SENTIMENT_ID2LABEL.get(lbl, str(lbl)),
                        "pred_label": SENTIMENT_ID2LABEL.get(p, str(p)),
                        "confidence": round(prob_row[p], 4),
                    })
                global_idx += 1

    metrics = compute_sentiment_metrics(all_preds, all_refs)
    log.info(f"Sent — Acc: {metrics['sentiment_accuracy']:.4f} | "
             f"Macro-F1: {metrics['sentiment_macro_f1']:.4f}")
    return metrics, error_samples


def evaluate_qa(pipeline, data_dir, tokenizer, save_errors: int = 0):
    from data.collator import MultiTaskDataCollator
    from data.datasets import QADataset
    from evaluation.metrics import _normalize_answer, compute_qa_metrics

    test_path = os.path.join(data_dir, "qa_test.json")
    if not os.path.exists(test_path):
        log.warning(f"ไม่พบ {test_path}")
        return {}, []

    dataset = QADataset(test_path, tokenizer, max_length=512)
    loader  = DataLoader(dataset, batch_size=16,
                         collate_fn=MultiTaskDataCollator(tokenizer),
                         shuffle=False)

    all_preds, all_refs = [], []
    error_samples = []
    global_idx = 0

    pipeline.model.eval()
    with torch.no_grad():
        for batch in loader:
            ids    = batch["input_ids"].to(pipeline.device)
            mask   = batch["attention_mask"].to(pipeline.device)
            ctx    = batch.get("context_start")
            hidden, _ = pipeline.model.encoder(ids, mask)
            s_logits, e_logits = pipeline.model.qa_head(hidden, ctx)

            # Mask out padding positions using attention_mask
            if mask is not None:
                pad_mask = (mask == 0)
                s_logits = s_logits.masked_fill(pad_mask, torch.finfo(s_logits.dtype).min)
                e_logits = e_logits.masked_fill(pad_mask, torch.finfo(e_logits.dtype).min)

            # decode ทีละ sample ด้วย constrained joint span search
            MAX_ANSWER_LEN = 30
            for i in range(ids.size(0)):
                ctx_s = ctx[i].item() if ctx is not None else 0
                seq_len = (mask[i] == 1).sum().item()

                best_score = float("-inf")
                best_s, best_e = ctx_s, ctx_s

                for s in range(ctx_s, seq_len):
                    for e in range(s, min(s + MAX_ANSWER_LEN, seq_len)):
                        score = s_logits[i, s].item() + e_logits[i, e].item()
                        if score > best_score:
                            best_score = score
                            best_s, best_e = s, e

                answer_ids = batch["input_ids"][i][best_s:best_e + 1].tolist()
                pred_text  = tokenizer.decode(answer_ids, skip_special_tokens=True)
                all_preds.append({"prediction_text": pred_text})

                # ref จาก dataset โดยตรง — ใช้ global_idx
                ex = dataset.examples[global_idx]
                raw_answers = ex.get("answers", [])
                answers = raw_answers if isinstance(raw_answers, list) else raw_answers.get("text", [])
                all_refs.append({"answers": {"text": answers}})

                if save_errors > 0 and len(error_samples) < save_errors and answers:
                    is_em = any(
                        _normalize_answer(pred_text) == _normalize_answer(ans)
                        for ans in answers
                    )
                    if not is_em:
                        ctx_text = ex["context"]
                        error_samples.append({
                            "question": ex["question"],
                            "context_preview": ctx_text[:280] + ("..." if len(ctx_text) > 280 else ""),
                            "gold_answers": answers,
                            "pred_answer": pred_text,
                        })
                global_idx += 1

    # print top 5 samples for debugging
    log.info("=== Sample Predictions ===")
    for i in range(min(5, len(all_preds))):
        log.info(f"Ref:  {all_refs[i]['answers']['text']}")
        log.info(f"Pred: {all_preds[i]['prediction_text']}")
        log.info("-" * 30)

    metrics = compute_qa_metrics(all_preds, all_refs)
    log.info(f"QA   — EM: {metrics['qa_exact_match']:.4f} | "
             f"F1: {metrics['qa_f1']:.4f}")
    return metrics, error_samples


def main():
    args = parse_args()

    # ── Load pipeline ──────────────────────────────────────────────────
    from inference.pipeline import ThaiNLPPipeline
    pipeline  = ThaiNLPPipeline(
        model_dir=args.model_dir,
        device=args.device,
        checkpoint_name=args.checkpoint_name,
    )
    tokenizer = pipeline.tokenizer

    # ── Evaluate ───────────────────────────────────────────────────────
    all_metrics = {}
    all_errors = {}
    tasks = ["ner", "sentiment", "qa"] if args.task == "all" else [args.task]

    fn_map = {
        "ner":       evaluate_ner,
        "sentiment": evaluate_sentiment,
        "qa":        evaluate_qa,
    }

    for task in tasks:
        log.info(f"── evaluating {task} ──")
        metrics, errors = fn_map[task](
            pipeline, args.data_dir, tokenizer, save_errors=args.save_errors
        )
        all_metrics[task] = metrics
        if args.save_errors > 0:
            all_errors[task] = errors

    # ── Summary ────────────────────────────────────────────────────────
    log.info("══ summary ══════════════════════")
    for task, m in all_metrics.items():
        log.info(f"{task}: { {k: f'{v:.4f}' for k, v in m.items()} }")

    # ── Save JSON ──────────────────────────────────────────────────────
    if args.output:
        payload = dict(all_metrics)
        if args.save_errors > 0:
            payload["error_samples"] = all_errors
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        log.info(f"metrics saved → {args.output}")


if __name__ == "__main__":
    main()