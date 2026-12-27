import json
from pathlib import Path

def evaluate(dataset_path: str, runner_fn) -> dict:
    rows = [json.loads(line) for line in Path(dataset_path).read_text().splitlines() if line.strip()]
    total = len(rows)
    citation_hits = 0
    correct_abstentions = 0
    expected_abstentions = 0

    for row in rows:
        result = runner_fn(row["question"])
        expected_ids = set(row.get("expected_chunk_ids", []))
        if not expected_ids:
            expected_abstentions += 1
            if result.abstained:
                correct_abstentions += 1
        else:
            got_ids = {c.chunk_id for c in result.citations}
            if got_ids & expected_ids:
                citation_hits += 1

    return {
        "total_queries": total,
        "citation_hit_rate": round(citation_hits / max(total - expected_abstentions, 1), 3),
        "abstention_accuracy": round(correct_abstentions / max(expected_abstentions, 1), 3),
    }