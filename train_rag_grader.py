"""
train_rag_grader.py — Fine-tune a compact encoder to grade RAG answer faithfulness.

Input:  dataset.jsonl  (fields: question, context, answer, label)
Model:  distilroberta-base -> 2-class sequence classifier
Output: ./rag-faithfulness-grader  (model + tokenizer), optionally pushed to HF Hub

Designed to run on a free Kaggle T4/P100 notebook in a few minutes.

Kaggle quick start (paste into a cell):
    !pip -q install "transformers>=4.44" "datasets>=2.20" evaluate scikit-learn accelerate
    # upload dataset.jsonl as a Kaggle dataset, or run build_dataset.py first
    import os; os.environ["HF_TOKEN"] = "hf_xxx"   # your write token (Add-ons > Secrets is safer)
    !python train_rag_grader.py --data dataset.jsonl --push_to hub_username/rag-faithfulness-grader

Local run (CPU ok for this small set, just slower):
    python3 train_rag_grader.py --data dataset.jsonl --epochs 4
"""

import argparse
import json
import os


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset.jsonl")
    ap.add_argument("--base", default="distilroberta-base")
    ap.add_argument("--out", default="rag-faithfulness-grader")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--push_to", default="", help="HF repo id, e.g. user/rag-faithfulness-grader")
    args = ap.parse_args()

    # Imported here so --help works without the heavy deps installed.
    import numpy as np
    import evaluate
    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    rows = load_rows(args.data)
    labels = [r["label"] for r in rows]
    train_rows, eval_rows = train_test_split(
        rows, test_size=0.2, random_state=42, stratify=labels
    )

    tok = AutoTokenizer.from_pretrained(args.base)

    def to_features(batch):
        # Pair encoding: the question+context is sequence A, the answer is sequence B.
        a = [f"Question: {q} Context: {c}" for q, c in zip(batch["question"], batch["context"])]
        enc = tok(a, batch["answer"], truncation=True, max_length=args.max_len)
        enc["labels"] = batch["label"]
        return enc

    cols = ["question", "context", "answer", "label"]
    train_ds = Dataset.from_list(train_rows).map(
        to_features, batched=True, remove_columns=cols
    )
    eval_ds = Dataset.from_list(eval_rows).map(
        to_features, batched=True, remove_columns=cols
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base,
        num_labels=2,
        id2label={0: "hallucinated", 1: "faithful"},
        label2id={"hallucinated": 0, "faithful": 1},
    )

    acc = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def metrics(eval_pred):
        logits, y = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": acc.compute(predictions=preds, references=y)["accuracy"],
            "f1": f1.compute(predictions=preds, references=y, average="macro")["f1"],
        }

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs * 2,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )

    trainer.train()
    final = trainer.evaluate()
    print("Final eval:", {k: round(v, 4) for k, v in final.items() if isinstance(v, float)})

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved model to ./{args.out}")

    if args.push_to:
        token = os.environ.get("HF_TOKEN")
        model.push_to_hub(args.push_to, token=token)
        tok.push_to_hub(args.push_to, token=token)
        print(f"Pushed to https://huggingface.co/{args.push_to}")


if __name__ == "__main__":
    main()
