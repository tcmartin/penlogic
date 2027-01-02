"""Collect the opt-in compact runtime without the source GGUF or training data."""

from pathlib import Path
import sys, shutil, subprocess


def pack(model, dest):
    src = Path(__file__).resolve().parent
    dest.mkdir()
    (dest / "src").mkdir()
    for name in (
        "mini",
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
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
