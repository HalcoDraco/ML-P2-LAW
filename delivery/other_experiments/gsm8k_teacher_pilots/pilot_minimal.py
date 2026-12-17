"""Replay the two medium prompts through both the pilot and training filters. No API."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import Mock

from tokenizers import Tokenizer

from pilot_luna import check
from law_refinement.training.post_training.revisions import Draft, Question, targets
from law_refinement.training.post_training.teacher import assemble, number

from law_refinement.paths import OUTPUTS

ROOT = OUTPUTS / 'gsm8k_teacher_pilots'  # the private pilot runs (not shipped) and the regenerated tables
SOURCE = ROOT / "runs/luna-pilot-medium"


def compare(folder, label, include_retries, *, retry_after_format=False):
    for name in ("drafts.jsonl", "tokenizer.json"):
        assert (folder / name).read_bytes() == (SOURCE / name).read_bytes()
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    rows = list(map(json.loads, (folder / "drafts.jsonl").read_text().splitlines()))
    events = list(map(json.loads, (folder / "outcomes.jsonl").read_text().splitlines()))
    if not include_retries:
        events = [e for e in events if e["attempt"] == 1]
    if retry_after_format:
        # Replay only the recorded retries that would still be needed after formatting.
        passed = {e["index"] for e in events if e["attempt"] == 1 and
                  check(rows[e["index"]], e["reply"], tok, restore=True)["reason"] == "accepted"}
        events = [e for e in events if e["attempt"] == 1 or e["index"] not in passed]
    assert len(events) == len({(e["index"], e["attempt"]) for e in events})
    assert all(e["status"] == "completed" and e["effort"] == "medium" for e in events)
    last = {e["index"]: e for e in events}
    assert set(last) == set(range(len(rows))) and len(rows) == 200
    usd = sum(e["usd"] for e in events)
    for restore in ((True,) if retry_after_format else (False, True)):
        results = []
        for i, row in enumerate(rows):
            event = last[i]
            reply = event["reply"]
            score = check(row, reply, tok, restore=restore)
            if not restore:
                assert score["reason"] == event["reason"]
            else:
                q = Question(row["question"], [1]*row["prefix"], row["gold"], row["reference"])
                draft = Draft(q, row["m"], row["draft"], row["value"], None, None, row["rank"])
                teacher = Mock()
                teacher.repair.return_value = [assemble(draft.code, reply) if reply.strip() != "CONFLICT" else ""]
                items, metrics = targets([draft], tok, teacher, 0, .5, minimal=True)
                teacher.repair.assert_called_once_with([(q.text, draft.code, q.reference)])
                assert len(items) == int(score["reason"] == "accepted")
                if items:
                    assert metrics["token_edits"] == [score["distance"]]
                    assert metrics["changed_positions"] == [score["changed_positions"]]
                    assert tok.decode(items[0][1][:-1], skip_special_tokens=False) == score["code"]
                    assert number(score["code"], repair=True) == event["value"]
            results.append(score)
        counts = Counter(r["reason"] for r in results)
        good = [r for r in results if r["reason"] == "accepted"]
        print(label, restore, counts)
        yield dict(prompt=label, restore=restore, calls=len(events), cases=len(rows),
                   numeric=sum("distance" in r for r in results), accepted=len(good),
                   median_edits=median(r["distance"] for r in good),
                   median_position_changes=median(r["changed_positions"] for r in good),
                   within_five=sum(r["distance"] <= 5 for r in good),
                   usd=round(usd, 8), usd_per_1000_accepted=round(1000*usd/len(good), 4))


if __name__ == "__main__":
    rows = [*compare(SOURCE, "previous", False), *compare(SOURCE, "previous+retry", True),
            *compare(SOURCE, "previous+selective-retry-replay", True, retry_after_format=True),
            *compare(SOURCE.with_name(SOURCE.name+"-minimal"), "minimal", False)]
    with (ROOT/"luna_minimal.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
