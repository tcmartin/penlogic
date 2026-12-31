"""Fixed development/held-out split for ARC-AGI-3 games.

A game is held out when sha256("arc3-split-v1:" + base_id), read as a fraction of 2**256,
is below 0.4. The base id is the four-character prefix, so new versions of a game stay on
the same side. Games that appear later get the same rule.
"""

import hashlib, json, sys

SALT = "arc3-split-v1:"
THRESHOLD = 0.4


def held_out(game_id):
    base = game_id.split("-", 1)[0]
    h = int(hashlib.sha256((SALT + base).encode()).hexdigest(), 16)
    return h / 2**256 < THRESHOLD


GAMES = sorted("""ar25 bp35 cd82 cn04 dc22 ft09 g50t ka59 lf52 lp85 ls20 m0r0 r11l
re86 s5i5 sb26 sc25 sk48 sp80 su15 tn36 tr87 tu93 vc33 wa30""".split())

if __name__ == "__main__":
    split = dict(
        rule=__doc__.strip(),
        source="25 public ARC-AGI-3 games listed by https://arcprize.org/api/games on 2026-12-31",
        development=[g for g in GAMES if not held_out(g)],
        held_out=[g for g in GAMES if held_out(g)],
    )
    json.dump(split, sys.stdout, indent=1)
    print()
