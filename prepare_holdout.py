"""Recreate external sources and the anonymous arcade cache in a dedicated directory."""

import hashlib, logging, sys, subprocess
from pathlib import Path

FILES = {
    "medmcqa": (
        "openlifescienceai/medmcqa",
        "data/train",
        "b119434ba551517a6ec0ba1f7e0b4c029165ed284a4704f262ce37c791c493c5",
    ),
    "sciq": (
        "allenai/sciq",
        "data/train",
        "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167",
    ),
    "openbookqa": (
        "allenai/openbookqa",
        "main/train",
        "98148f8a54e62eb862346a75192d5fb824d6cbb68f2f59aecd793d39ecb5cd8b",
    ),
    "mmlu": (
        "cais/mmlu",
        "all/test",
        "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    ),
}


def fetch(root):
    for name, (repo, split, checksum) in FILES.items():
        target = root / (name + ".parquet")
        if not target.exists():
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{split}-00000-of-00001.parquet"
            scratch = target.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "--retry",
                    "3",
                    "--max-time",
                    "240",
                    "-fsSL",
                    url,
                    "-o",
                    str(scratch),
                ],
                check=True,
            )
            if hashlib.sha256(scratch.read_bytes()).hexdigest() != checksum:
                raise ValueError(name)
            scratch.rename(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
            raise ValueError(name)


def cache(root):
    import arc_agi

    logging.disable(logging.CRITICAL)
    a = arc_agi.Arcade(environments_dir=str(root / "environment_files"))
    games = sorted(set(g.game_id for g in a.get_environments()))
    if (
        hashlib.sha256("\n".join(games).encode()).hexdigest()
        != "350ed65f116e71e152687569402af7e59803fa40b12b7c0329fb2dd1a7b06f52"
    ):
        raise ValueError(
            "The available game versions have changed. The original comparison needs the saved cache."
        )
    for g in games:
        if a.make(g) is None:
            raise RuntimeError("Game download failed")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True)
    if "--arcade" in sys.argv:
        cache(root)
    else:
        fetch(root)
