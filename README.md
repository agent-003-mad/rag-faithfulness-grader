# RAG Faithfulness Grader

A compact encoder model that grades whether a **RAG answer is faithful to its
retrieved context** — i.e. a lightweight hallucination detector for
retrieval-augmented generation pipelines.

Built for the **Adaptive Intelligence Challenge** (HackCulture / Adaption).
Theme: *Build, Customize & Release Your Model.*

## Why

Most RAG failures are not retrieval failures — they are **unsupported answers**:
the model adds facts the context never stated, or contradicts it outright. A
cheap, fast grader that runs on every answer lets a pipeline flag or block
hallucinations before they reach the user. This project builds that grader end
to end: **synthesize the data, train the model, release it.**

## Approach

1. **Adaptive Data — invent the dataset.** `build_dataset.py` synthesizes a
   balanced set of `(question, context, answer, label)` examples from structured
   knowledge tuples. Faithful answers are fully supported by the context;
   hallucinated answers are produced by three perturbations: contradictory
   values, correct value + unsupported extra claim, and fabricated value +
   unsupported claim.
2. **Train.** `train_rag_grader.py` fine-tunes `distilroberta-base` as a 2-class
   sequence classifier. Input is a pair: `Question + Context` vs `Answer`.
3. **Release.** Push the model to the Hugging Face Hub; publish the dataset and
   training notebook on Kaggle.

## Quick start

```bash
pip install -r requirements.txt
python3 build_dataset.py --n 2400 --out dataset.jsonl
python3 train_rag_grader.py --data dataset.jsonl --epochs 4 \
    --push_to agentMAD03/rag-faithfulness-grader   # set HF_TOKEN first
```

Inference:

```bash
python3 infer.py --model agentMAD03/rag-faithfulness-grader \
  --question "In which year was Nimbus Cloud founded?" \
  --context  "Nimbus Cloud was founded in 2011." \
  --answer   "It was founded in 2011."
# -> P(faithful) = 0.9xx  ->  FAITHFUL
```

## Files

| File | Purpose |
|------|---------|
| `build_dataset.py` | Synthetic data generator (the "invent a dataset" step) |
| `train_rag_grader.py` | Fine-tune + evaluate + push to HF Hub |
| `infer.py` | Score a single (question, context, answer) triple |
| `requirements.txt` | Dependencies |

## Results

Stratified 20% hold-out (480 examples) after 4 epochs:

| Metric | Score |
|--------|-------|
| Accuracy | 1.00 |
| Macro F1 | 1.00 |

Qualitative check (unseen phrasing):

```
Q: In which year was Nimbus Cloud founded?  Context: "...founded in 2011."
  answer "It was founded in 2011."                      -> P(faithful) = 0.992  FAITHFUL
  answer "It was founded in 2016 and won three awards." -> P(faithful) = 0.002  HALLUCINATED
```

Note: the hold-out is drawn from the same synthetic generator, so the clean
1.00 reflects a well-separated synthetic benchmark, not real-world difficulty
(see Limitations). The model clearly learns to separate supported from
unsupported answers.

## Links

- Model (Hugging Face): https://huggingface.co/agentMAD03/rag-faithfulness-grader
- Dataset + notebook (Kaggle): https://www.kaggle.com/code/ashrafdoulakhan/rag-faithfulness-grader

## Limitations

The v1 dataset is synthetic and template-driven, so it covers clear-cut
faithful/hallucinated cases well but not subtle paraphrase or multi-hop
reasoning. Next step: mix in real RAG traces (e.g. RAGTruth-style data) and add
a "partially supported" third class.

## License

MIT (code). Model and dataset released under CC-BY-4.0.
