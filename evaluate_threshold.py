import json
from pathlib import Path


RESULTS_PATH = Path(
    "evaluation/retrieval_calibration_baseline.json"
)

THRESHOLDS = [
    0.1,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75
]


def evaluate_threshold(results, threshold):

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    blocked_in_domain = 0
    blocked_out_of_domain = 0

    for item in results:

        score = item["top_score"]

        passed = (
            score is not None
            and score >= threshold
        )

        answerable = item["answerable"]

        if passed and answerable:
            tp += 1

        elif passed and not answerable:
            fp += 1

        elif not passed and answerable:
            fn += 1

        else:
            tn += 1

        if not passed:

            if item["category"] == "in_domain_unanswerable":
                blocked_in_domain += 1

            elif item["category"] == "out_of_domain":
                blocked_out_of_domain += 1

    accuracy = (tp + tn) / len(results)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "blocked_in_domain": blocked_in_domain,
        "blocked_out_of_domain": blocked_out_of_domain
    }


def main():

    results = json.loads(
        RESULTS_PATH.read_text(encoding="utf-8")
    )

    evaluations = [
        evaluate_threshold(results, threshold)
        for threshold in THRESHOLDS
    ]

    print(
        f'{"Threshold":<12}'
        f'{"TP":<5}'
        f'{"TN":<5}'
        f'{"FP":<5}'
        f'{"FN":<5}'
        f'{"Accuracy":<12}'
        f'{"Precision":<12}'
        f'{"Recall":<10}'
        f'{"F1":<10}'
    )

    print("-" * 76)

    for item in evaluations:

        print(
            f'{item["threshold"]:<12.2f}'
            f'{item["tp"]:<5}'
            f'{item["tn"]:<5}'
            f'{item["fp"]:<5}'
            f'{item["fn"]:<5}'
            f'{item["accuracy"]:<12.4f}'
            f'{item["precision"]:<12.4f}'
            f'{item["recall"]:<10.4f}'
            f'{item["f1"]:<10.4f}'
        )

    print("\nSAFE THRESHOLDS (FN = 0):")

    safe = [
        item for item in evaluations
        if item["fn"] == 0
    ]

    for item in safe:

        print(
            f'Threshold: {item["threshold"]:.2f} | '
            f'Blocked in-domain: {item["blocked_in_domain"]} | '
            f'Blocked out-of-domain: {item["blocked_out_of_domain"]}'
        )

    output_path = Path(
        "evaluation/threshold_results.json"
    )

    output_path.write_text(
        json.dumps(
            evaluations,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()