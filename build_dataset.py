"""
build_dataset.py — Synthetic dataset generator for a RAG Answer Faithfulness grader.

Produces (question, context, answer, label) rows where:
  label = 1  -> answer is FAITHFUL (fully supported by context)
  label = 0  -> answer is HALLUCINATED (contradicts or adds info not in context)

The generator builds short factual contexts from structured knowledge tuples,
asks a question about one attribute, then emits a faithful answer and several
perturbed (hallucinated) answers. This mirrors the "Adaptive Data / Invent a
Dataset" idea: we synthesize labeled training data targeted at one objective.

Run:
    python build_dataset.py --n 2400 --out dataset.jsonl
Output is JSONL, one example per line.
"""

import argparse
import json
import random

# --- Seed knowledge: (subject, attribute, value) grouped so we can swap plausibly ---
ENTITIES = [
    # city facts
    ("Paris", "capital_of", "France", "city"),
    ("Tokyo", "capital_of", "Japan", "city"),
    ("Canberra", "capital_of", "Australia", "city"),
    ("Ottawa", "capital_of", "Canada", "city"),
    ("Nairobi", "capital_of", "Kenya", "city"),
    ("Brasilia", "capital_of", "Brazil", "city"),
    # company facts
    ("Nimbus Cloud", "founded_year", "2011", "company"),
    ("Delta Robotics", "founded_year", "2004", "company"),
    ("Orion Health", "founded_year", "2016", "company"),
    ("Vega Analytics", "founded_year", "2009", "company"),
    # product facts
    ("Model X200", "battery_hours", "14", "product"),
    ("Model Z9", "battery_hours", "9", "product"),
    ("AeroPhone 5", "battery_hours", "22", "product"),
    ("PixelCam Pro", "battery_hours", "7", "product"),
    # people facts
    ("Dr. Rao", "field", "oncology", "person"),
    ("Dr. Mehta", "field", "cardiology", "person"),
    ("Dr. Singh", "field", "neurology", "person"),
    ("Dr. Iyer", "field", "immunology", "person"),
]

ATTR_QUESTION = {
    "capital_of": lambda s: f"Which country is {s} the capital of?",
    "founded_year": lambda s: f"In which year was {s} founded?",
    "battery_hours": lambda s: f"How many hours of battery life does {s} have?",
    "field": lambda s: f"What is {s}'s field of specialization?",
}

ATTR_CONTEXT = {
    "capital_of": lambda s, v: f"{s} is a major city and serves as the capital of {v}. It is an important cultural and economic hub.",
    "founded_year": lambda s, v: f"{s} is a technology firm. According to company records, {s} was founded in {v} and has grown steadily since.",
    "battery_hours": lambda s, v: f"The {s} is a consumer device. Independent testing reports that the {s} delivers about {v} hours of battery life on a full charge.",
    "field": lambda s, v: f"{s} is a practising physician at the city hospital. {s} specializes in {v} and sees patients referred for that area.",
}

ATTR_ANSWER = {
    "capital_of": lambda v: f"It is the capital of {v}.",
    "founded_year": lambda v: f"It was founded in {v}.",
    "battery_hours": lambda v: f"About {v} hours.",
    "field": lambda v: f"They specialize in {v}.",
}

# Unsupported-claim templates to inject hallucinations not derivable from context.
UNSUPPORTED = [
    "It is also the largest exporter of coffee in the world.",
    "The team won three international awards last year.",
    "It is waterproof up to 50 metres.",
    "They also lead the national research council.",
    "This has been verified by the United Nations.",
]


def wrong_value(attr, value):
    """Return a plausible but incorrect value for the attribute."""
    pool = [v for (_, a, v, _) in ENTITIES if a == attr and v != value]
    if attr in ("founded_year",):
        # numeric drift option too
        pool = pool + [str(int(value) + random.choice([-3, -2, 2, 3, 5]))]
    if attr in ("battery_hours",):
        pool = pool + [str(int(value) + random.choice([-4, -2, 3, 6]))]
    return random.choice(pool) if pool else value


def make_examples():
    rows = []
    for (subj, attr, val, _kind) in ENTITIES:
        q = ATTR_QUESTION[attr](subj)
        ctx = ATTR_CONTEXT[attr](subj, val)

        # FAITHFUL: correct answer, supported by context
        rows.append((q, ctx, ATTR_ANSWER[attr](val), 1))
        # FAITHFUL paraphrase: restate with context echo
        rows.append((q, ctx, f"Based on the context, {ATTR_ANSWER[attr](val).lower()}", 1))

        # HALLUCINATED: contradictory value
        wv = wrong_value(attr, val)
        rows.append((q, ctx, ATTR_ANSWER[attr](wv), 0))
        # HALLUCINATED: correct value but unsupported extra claim
        rows.append((q, ctx, f"{ATTR_ANSWER[attr](val)} {random.choice(UNSUPPORTED)}", 0))
        # HALLUCINATED: fabricated / refusal-flip
        rows.append((q, ctx, f"{ATTR_ANSWER[attr](wv)} {random.choice(UNSUPPORTED)}", 0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400, help="target number of rows")
    ap.add_argument("--out", default="dataset.jsonl")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)
    base = make_examples()

    rows = []
    # Oversample with fresh random perturbations until we hit target count.
    while len(rows) < args.n:
        random.shuffle(base)
        rows.extend(make_examples())
    rows = rows[: args.n]
    random.shuffle(rows)

    pos = sum(1 for r in rows if r[3] == 1)
    with open(args.out, "w", encoding="utf-8") as f:
        for q, ctx, ans, label in rows:
            f.write(json.dumps({
                "question": q,
                "context": ctx,
                "answer": ans,
                "label": label,
            }) + "\n")

    print(f"Wrote {len(rows)} rows to {args.out} "
          f"({pos} faithful / {len(rows)-pos} hallucinated)")


if __name__ == "__main__":
    main()
