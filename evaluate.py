"""Reference labels are reviewed substrings, independent of retrieval scores."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from ingestion import index
from retrieval import Retriever

CASES = json.loads(Path(__file__).with_name("questions.json").read_text())


def run(strategy, mode):
    engine = Retriever(index(strategy=strategy))
    latencies = []
    ranks = []
    correct = answered = abstained = unknown = 0
    for q, doc, section, quote in CASES:
        start = perf_counter_ns()
        hits = engine.search(q, mode=mode)
        latencies.append((perf_counter_ns() - start) / 1e6)
        c = engine.evidence(q, mode=mode)
        if doc is None:
            unknown += 1
            abstained += int(c is None)
            answered += int(c is not None)
            continue

        def relevant(item, doc=doc, section=section, quote=quote):
            return (
                item.source.startswith(doc)
                and item.section == section
                and quote in item.text
            )

        assert any(relevant(x) for x in engine.clauses), q
        rank = next((i for i, h in enumerate(hits, 1) if relevant(h.clause)), 0)
        ranks.append(rank)
        answered += int(c is not None)
        correct += int(c is not None and relevant(c))
    return [
        strategy,
        mode,
        f"{ranks.count(1) / len(ranks):.1%}",
        f"{sum(bool(r) for r in ranks) / len(ranks):.1%}",
        f"{sum(1 / r if r else 0 for r in ranks) / len(ranks):.3f}",
        f"{correct}/{answered}",
        f"{abstained}/{unknown}",
        f"{median(latencies):.2f}",
    ]


if __name__ == "__main__":
    print(
        "| Split | Search | Recall@1 | Recall@5 | MRR@5 | Correct citations / answered | Abstained / unknown | Median ms |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for strategy in ["clause", "paragraph"]:
        for mode in ["bm25", "vector", "hybrid"]:
            print("| " + " | ".join(run(strategy, mode)) + " |")
