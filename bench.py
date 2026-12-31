import json, sys, hashlib
from pathlib import Path
from collections import Counter
import solve
from seeds import MANUAL

base = Path(__file__).resolve().parents[1] / "no-neural-bbh"
sys.path.insert(0, str(base))
from grade import correct


def run(final):
    saved = base / "results/llm_direct_dev.jsonl"
    rows = list(map(json.loads, saved.read_text().splitlines()))
    ref = {(r["task"], r["i"]): r for r in rows}
    assert len(rows) == len(ref) == 1350
    print(
        "task                                        qwen v1 plain manual full strict_manual strict answered"
    )
    scores = Counter()
    records = []
    for path in sorted((base / "dev").glob("*.json")):
        task = path.stem
        data = json.loads(path.read_text())
        assert len(data) == 50
        count = Counter()
        for i in (range(10, 50) if final else range(10)):
            q, y = data[i]["input"], data[i]["target"]
            r = ref[task, i]
            assert r["target"] == y and correct(r["output"], y) == r["ok"]
            preds = {"qwen": r["output"]}
            for name, lex, v in [
                ("v1", solve.LEX, 1),
                ("plain", {}, 2),
                ("manual", MANUAL, 2),
                ("full", solve.LEX, 2),
                ("strict_manual", MANUAL, 2),
                ("strict", solve.COMBINED, 2),
            ]:
                try:
                    preds[name] = solve.answer(
                        q, lex, v, guess=not name.startswith("strict")
                    )
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    StopIteration,
                    SyntaxError,
                ) as e:
                    preds[name] = ""
                    if not final and name == "full":
                        print(task, i, repr(e), q[-100:])
            hit = {k: int(correct(a, y)) for k, a in preds.items()}
            if not final and not hit["full"] and "--errors" in sys.argv:
                print(task, i, preds["full"], y, q[-110:])
            count.update(hit)
            count["won"] += hit["strict"] > hit["qwen"]
            count["lost"] += hit["strict"] < hit["qwen"]
            count["answered"] += bool(preds["strict"])
            records.append(
                dict(task=task, i=i, target=y, predictions=preds, correct=hit)
            )
        print(
            f"{task:43}",
            *(
                count[k]
                for k in [
                    "qwen",
                    "v1",
                    "plain",
                    "manual",
                    "full",
                    "strict_manual",
                    "strict",
                    "answered",
                ]
            ),
        )
        scores.update(count)
    print(len(records), scores)
    if final:
        Path("predictions.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
        for f in [
            Path("solve.py"),
            Path("extra.py"),
            Path("seeds.py"),
            Path("bench.py"),
            Path("lexicon.json"),
            saved,
            base / "grade.py",
        ]:
            print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    run("--final" in sys.argv)
