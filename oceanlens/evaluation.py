"""Held-out, hand-labeled evaluation sets for the OceanLens NLP pipeline.

Evaluation phrases are deliberately separate from nlp.TRAINING_DATA. They are
not used to fit the intent model and make the reported scores reproducible.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from oceanlens.nlp import INTENT_MODEL, TRAINING_DATA, extract_entities

INTENT_TEST_DATA = [
    ("How warm is the ocean on average", "average"),
    ("Give the mean temperature of nearby seas", "average"),
    ("Return the usual SST across the month", "average"),
    ("Find average sea water temperature", "average"),
    ("Where does the sea reach its highest heat", "maximum"),
    ("Show the hottest water measurement", "maximum"),
    ("Get maximum surface ocean reading", "maximum"),
    ("Find the upper SST extreme", "maximum"),
    ("Which ocean reading is coolest", "minimum"),
    ("Show the lowest SST measurement", "minimum"),
    ("Find the minimum water value", "minimum"),
    ("Where was sea temp at its coldest", "minimum"),
    ("Monitor temperatures as they change through the years", "trend"),
    ("Plot the ocean warming sequence", "trend"),
    ("How does SST vary over the timeline", "trend"),
    ("Measure change per year", "trend"),
    ("Contrast water temperatures for India versus Australia", "compare"),
    ("Sort the basins by how warm they are", "compare"),
    ("Show which region differs most in SST", "compare"),
    ("Put Pacific and Atlantic temperatures side by side", "compare"),
]

# Labels include canonical parameter, location list, and normalized inclusive date range.
ENTITY_TEST_DATA = [
    {"text": "Provide mean SST near Japan for October 2022",
     "locations": ["Japan"], "parameters": ["sea_surface_temperature"],
     "dates": ("2022-10-01", "2022-10-31")},
    {"text": "Compare sea temperature in the Indian and Pacific Oceans between 2021 and 2022",
     "locations": ["Indian Ocean", "Pacific Ocean"], "parameters": ["sea_surface_temperature"],
     "dates": ("2021-01-01", "2022-12-31")},
    {"text": "Where is ocean temperature warmest near Brazil from July 2-9, 2023",
     "locations": ["Brazil"], "parameters": ["sea_surface_temperature"],
     "dates": ("2023-07-02", "2023-07-09")},
    {"text": "Check SST around Indonesia in last 2 months",
     "locations": ["Indonesia"], "parameters": ["sea_surface_temperature"],
     "dates": "last_2_months"},
    {"text": "How cold was surface temperature in New Zealand on 2020-02-29",
     "locations": ["New Zealand"], "parameters": ["sea_surface_temperature"],
     "dates": ("2020-02-29", "2020-02-29")},
    {"text": "Temperature near China in September 2024",
     "locations": ["China"], "parameters": ["sea_surface_temperature"],
     "dates": ("2024-09-01", "2024-09-30")},
]
EVALUATION_REFERENCE_DATE = date(2026, 12, 10)


def evaluate_intents() -> dict[str, Any]:
    """Return measured held-out classification metrics and confusion matrix."""
    training_texts = {text.casefold() for text, _ in TRAINING_DATA}
    heldout_texts = [text for text, _ in INTENT_TEST_DATA]
    if any(text.casefold() in training_texts for text in heldout_texts):
        raise RuntimeError("Intent evaluation leakage: a held-out phrase appears in training data.")
    actual = [label for _, label in INTENT_TEST_DATA]
    predicted = INTENT_MODEL.predict(heldout_texts).tolist()
    labels = sorted(set(actual))
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, average="macro", zero_division=0
    )
    per_class = {}
    p, r, f, s = precision_recall_fscore_support(actual, predicted, labels=labels, average=None, zero_division=0)
    for label, p_value, r_value, f_value, count in zip(labels, p, r, f, s):
        per_class[label] = {"precision": float(p_value), "recall": float(r_value),
                            "f1": float(f_value), "support": int(count)}
    return {"accuracy": float(accuracy_score(actual, predicted)), "precision_macro": float(precision),
            "recall_macro": float(recall), "f1_macro": float(f1), "support": len(actual),
            "labels": labels, "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
            "per_class": per_class}


def _prf(gold: Counter, predicted: Counter) -> dict[str, float | int]:
    true_positive = sum((gold & predicted).values())
    false_positive = sum((predicted - gold).values())
    false_negative = sum((gold - predicted).values())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "true_positive": true_positive, "false_positive": false_positive,
            "false_negative": false_negative}


def evaluate_entities() -> dict[str, Any]:
    """Evaluate exact normalized region, parameter, and date extraction."""
    training_texts = {text.casefold() for text, _ in TRAINING_DATA}
    if any(example["text"].casefold() in training_texts for example in ENTITY_TEST_DATA):
        raise RuntimeError("Entity evaluation leakage: a held-out phrase appears in training data.")
    gold = {kind: Counter() for kind in ("locations", "parameters", "dates")}
    predicted = {kind: Counter() for kind in gold}
    for example_id, example in enumerate(ENTITY_TEST_DATA):
        entities = extract_entities(example["text"], EVALUATION_REFERENCE_DATE)
        for value in example["locations"]:
            gold["locations"].update([(example_id, value)])
        for value in entities["locations"]:
            predicted["locations"].update([(example_id, value)])
        for value in example["parameters"]:
            gold["parameters"].update([(example_id, value)])
        for value in entities["parameters"]:
            predicted["parameters"].update([(example_id, value)])
        expected_dates = example["dates"]
        if expected_dates == "last_2_months":
            expected_dates = ((EVALUATION_REFERENCE_DATE.replace(year=2026, month=10)).isoformat(),
                              EVALUATION_REFERENCE_DATE.isoformat())
        if expected_dates is not None:
            gold["dates"].update([(example_id, expected_dates)])
        if entities["start_date"] is not None and entities["end_date"] is not None:
            predicted["dates"].update([(example_id, (entities["start_date"], entities["end_date"]))])
    category_scores = {kind: _prf(gold[kind], predicted[kind]) for kind in gold}
    pooled_gold = sum(gold.values(), Counter())
    pooled_predicted = sum(predicted.values(), Counter())
    return {"micro": _prf(pooled_gold, pooled_predicted), "by_category": category_scores,
            "examples": len(ENTITY_TEST_DATA)}


if __name__ == "__main__":
    import json
    print(json.dumps({"intent": evaluate_intents(), "entities": evaluate_entities()}, indent=2))
