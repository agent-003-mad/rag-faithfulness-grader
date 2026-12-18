"""
infer.py — Score a RAG answer for faithfulness with the trained grader.

    python3 infer.py --model ./rag-faithfulness-grader \
        --question "In which year was Nimbus Cloud founded?" \
        --context "Nimbus Cloud was founded in 2011." \
        --answer "It was founded in 2011."

Prints P(faithful). Load from the Hugging Face Hub by passing --model user/repo.
"""
import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def score(model_dir, question, context, answer, max_len=256):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    a = f"Question: {question} Context: {context}"
    enc = tok(a, answer, truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        prob = model(**enc).logits.softmax(-1)[0]
    return float(prob[1])  # index 1 == "faithful"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rag-faithfulness-grader")
    ap.add_argument("--question", required=True)
    ap.add_argument("--context", required=True)
    ap.add_argument("--answer", required=True)
    args = ap.parse_args()
    p = score(args.model, args.question, args.context, args.answer)
    verdict = "FAITHFUL" if p >= 0.5 else "HALLUCINATED"
    print(f"P(faithful) = {p:.3f}  ->  {verdict}")
