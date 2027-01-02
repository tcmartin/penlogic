"""Run the actual portable scorer on every question in the earlier noun transfer probe."""

import os, sys
from pathlib import Path
from episode_fit import groups, episodes
from weight_space import Space, ROOT
from binding import predict


def main(bundle, archive):
    os.environ["PENLOGIC_FOLD"] = str(bundle / "chat.plc")
    os.environ["PENLOGIC_SKILLS"] = str(bundle / "skills")
    s = Space(ROOT)
    terms = list(s.index)
    groups_test = groups(archive, s)[1::2]
    hits = 0
    for idx, (a, b) in enumerate(episodes(groups_test, 400, 782)):
        pairs = [(terms[w], str(i // 2)) for i, w in enumerate(a)]
        hits += sum(predict(pairs, terms[w]) == str(i // 3) for i, w in enumerate(b))
        if (idx + 1) % 100 == 0:
            print(idx + 1, "episodes", hits, "of", 15 * (idx + 1), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
