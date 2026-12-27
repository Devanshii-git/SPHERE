import argparse
import os

import spacy
from spacy.scorer import Scorer
from spacy.tokens import DocBin
from spacy.training import Example


# Defaults
DEFAULT_MODEL_DIR = os.path.join("ner_model", "output", "model-best")
DEFAULT_TRAIN_DATA = os.path.join("data", "ner", "train.spacy")
DEFAULT_DEV_DATA = os.path.join("data", "ner", "dev.spacy")
DEFAULT_TEST_DATA = os.path.join("data", "ner", "test.spacy")


def _score_split(nlp, data_path: str) -> dict:
    """Score a single data split and return the scores dict."""
    doc_bin = DocBin().from_disk(data_path)
    gold_docs = list(doc_bin.get_docs(nlp.vocab))

    examples = []
    for gold_doc in gold_docs:
        pred_doc = nlp(gold_doc.text)
        example = Example(pred_doc, gold_doc)
        examples.append(example)

    scorer = Scorer()
    return scorer.score(examples)


def _print_scores(label: str, scores: dict) -> None:
    """Pretty-print P / R / F1 for one split."""
    ents_p = scores.get("ents_p", 0)
    ents_r = scores.get("ents_r", 0)
    ents_f = scores.get("ents_f", 0)
    print(f"  {label + ' Precision':>25s} : {ents_p:.4f}")
    print(f"  {label + ' Recall':>25s} : {ents_r:.4f}")
    print(f"  {label + ' F1':>25s} : {ents_f:.4f}")


def _print_per_type(scores: dict) -> None:
    """Print per-entity-type breakdown."""
    per_type = scores.get("ents_per_type", {})
    if per_type:
        print(f"\n  {'Entity Type':<25s} {'P':>8s} {'R':>8s} {'F1':>8s}")
        print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
        for ent_type, type_scores in sorted(per_type.items()):
            p = type_scores.get("p", 0)
            r = type_scores.get("r", 0)
            f = type_scores.get("f", 0)
            print(f"  {ent_type:<25s} {p:>8.4f} {r:>8.4f} {f:>8.4f}")


def _score_relaxed_split(nlp, data_path: str) -> dict:
    """
    Score boundary-relaxed (partial character overlap) span matching per entity type.
    A predicted span matches at most one unseen gold span with the same label and
    non-empty character overlap (pred.start_char < gold.end_char and pred.end_char > gold.start_char).
    """
    doc_bin = DocBin().from_disk(data_path)
    gold_docs = list(doc_bin.get_docs(nlp.vocab))

    tp_by_type: dict[str, int] = {}
    fp_by_type: dict[str, int] = {}
    fn_by_type: dict[str, int] = {}

    for gold_doc in gold_docs:
        pred_doc = nlp(gold_doc.text)
        gold_ents = [(e.start_char, e.end_char, e.label_) for e in gold_doc.ents]
        pred_ents = [(e.start_char, e.end_char, e.label_) for e in pred_doc.ents]
        matched_gold = set()

        for ps, pe, plbl in pred_ents:
            hit_idx = None
            for gi, (gs, ge, glbl) in enumerate(gold_ents):
                if gi not in matched_gold and glbl == plbl and ps < ge and pe > gs:
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_gold.add(hit_idx)
                tp_by_type[plbl] = tp_by_type.get(plbl, 0) + 1
            else:
                fp_by_type[plbl] = fp_by_type.get(plbl, 0) + 1

        for gi, (_, _, glbl) in enumerate(gold_ents):
            if gi not in matched_gold:
                fn_by_type[glbl] = fn_by_type.get(glbl, 0) + 1

    all_labels = sorted(set(tp_by_type) | set(fp_by_type) | set(fn_by_type))
    per_type = {}
    tot_tp = tot_fp = tot_fn = 0
    for lbl in all_labels:
        tp = tp_by_type.get(lbl, 0)
        fp = fp_by_type.get(lbl, 0)
        fn = fn_by_type.get(lbl, 0)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        per_type[lbl] = {"p": p, "r": r, "f": f}

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    return {
        "ents_p": micro_p,
        "ents_r": micro_r,
        "ents_f": micro_f,
        "ents_per_type": per_type,
    }


def evaluate_ner(
    model_dir: str = DEFAULT_MODEL_DIR,
    train_data: str = DEFAULT_TRAIN_DATA,
    dev_data: str = DEFAULT_DEV_DATA,
    test_data: str = DEFAULT_TEST_DATA,
) -> dict:
    """
    Evaluate the NER model on Train, Dev, and Test splits.

    Returns a dict with keys 'train', 'dev', 'test', each containing
    the full spaCy scores dict for that split.
    """
    nlp = spacy.load(model_dir)
    print(f"Loaded model from: {model_dir}")
    print(f"Pipeline components: {nlp.pipe_names}")

    results = {}

    # ── Train split ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  NER MODEL — EVALUATION REPORT")
    print("=" * 60)

    if os.path.exists(train_data):
        print("\n  ── TRAIN SET ──")
        results["train"] = _score_split(nlp, train_data)
        _print_scores("Train", results["train"])
    else:
        print(f"\n  ⚠ Train data not found: {train_data}")

    # ── Dev split ──────────────────────────────────────────────
    if os.path.exists(dev_data):
        print("\n  ── DEV SET ──")
        results["dev"] = _score_split(nlp, dev_data)
        _print_scores("Dev", results["dev"])
    else:
        print(f"\n  ⚠ Dev data not found: {dev_data}")

    # ── Test split (the TRUE held-out evaluation) ──────────────
    if os.path.exists(test_data):
        print("\n  ── TEST SET (held-out) ──")
        results["test"] = _score_split(nlp, test_data)
        _print_scores("Test", results["test"])
    else:
        print(f"\n  ⚠ Test data not found: {test_data}")

    # ── Generalization gap ─────────────────────────────────────
    print("\n" + "-" * 60)
    train_f1 = results.get("train", {}).get("ents_f", 0)
    dev_f1 = results.get("dev", {}).get("ents_f", 0)
    test_f1 = results.get("test", {}).get("ents_f", 0)

    if train_f1 and test_f1:
        gap = train_f1 - test_f1
        status = "✓ Healthy" if gap < 5.0 else "✗ Overfitting"
        print(f"  Generalization Gap (Train-Test): {gap:.2f} pp  [{status}]")
    if train_f1 and dev_f1:
        gap = train_f1 - dev_f1
        print(f"  Train-Dev Gap:                   {gap:.2f} pp")

    # ── Per-type breakdown (from test set) ─────────────────────
    if "test" in results:
        print("\n  ── Per-Entity-Type Breakdown (Test Set, Strict) ──")
        _print_per_type(results["test"])
        relaxed = _score_relaxed_split(nlp, test_data)
        results["test_relaxed"] = relaxed
        print("\n  ── TEST SET (Relaxed Partial-Overlap) ──")
        _print_scores("Relaxed Test", relaxed)
        _print_per_type(relaxed)
    elif "dev" in results:
        print("\n  ── Per-Entity-Type Breakdown (Dev Set) ──")
        _print_per_type(results["dev"])

    print()
    return results


# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate spaCy NER model on Train / Dev / Test splits."
    )
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--train_data", default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--dev_data", default=DEFAULT_DEV_DATA)
    parser.add_argument("--test_data", default=DEFAULT_TEST_DATA)
    args = parser.parse_args()

    evaluate_ner(
        model_dir=args.model_dir,
        train_data=args.train_data,
        dev_data=args.dev_data,
        test_data=args.test_data,
    )
