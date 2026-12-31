from pathlib import Path
import json, sys


def ranked(data):
    return {k: sorted(v, key=lambda w: (-v[w], w))[:40] for k, v in data.items()}


if __name__ == "__main__":
    tables = {
        k: ranked(json.loads((Path(sys.argv[1]) / (k + ".json")).read_text()))
        for k in ["Qwen4", "Muse"]
    }
    Path("neighbors.json").write_text(
        json.dumps(tables, sort_keys=True, indent=1) + "\n"
    )
