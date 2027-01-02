"""Collect the opt-in compact runtime without the source GGUF or training data."""

from pathlib import Path
import sys, shutil, subprocess


def pack(model, dest, skills=None):
    src = Path(__file__).resolve().parent
    dest.mkdir()
    (dest / "src").mkdir()
    for name in (
        "mini",
        "practice",
        "ask_example",
        "binding",
        "meta_icl",
        "sequence_memory",
        "trace_school",
        "procedures",
        "quantity",
        "sense_memory",
        "reader",
        "category_transfer",
        "weight_space",
        "push_control",
        "folded_space",
    ):
        shutil.copyfile(src / (name + ".py"), dest / "src" / (name + ".py"))
    shutil.copyfile(src / "selectors.json", dest / "src/selectors.json")
    if skills:
        (dest / "skills/machines").mkdir(parents=True)
        for name in ("binding.bin", "binding.json"):
            if (skills / name).is_file():
                shutil.copyfile(skills / name, dest / "skills" / name)
        for table in skills.glob("*.pls"):
            shutil.copyfile(table, dest / "skills" / table.name)
        for graph in (skills / "machines").glob("*.json"):
            shutil.copyfile(graph, dest / "skills/machines" / graph.name)
    shutil.copyfile(model, dest / "chat.plc")
    for suffix in (".neighbors", ".metric", ".senses"):
        source = model.with_suffix(suffix)
        if source.exists():
            shutil.copyfile(source, dest / ("chat" + suffix))
            if suffix == ".senses":
                shutil.copyfile(
                    model.with_name("WordNet-LICENSE"), dest / "WordNet-LICENSE"
                )
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(src / "push_plan.cpp"),
            "-o",
            str(dest / "push-v1.so"),
        ],
        check=True,
    )
    prior = src.parent / "push-prior.json"
    if prior.exists():
        shutil.copyfile(prior, dest / prior.name)
    print(sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()), "bytes")


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))
