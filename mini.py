"""Tiny local interpreter for lessons, category rules and simulated pushing."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        help="Save lessons and rules as local plaintext and restore them on startup.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    os.environ["PENLOGIC_FOLD"] = str(root / "chat.plc")
    from weight_space import lesson, prompt
    from category_transfer import handle
    from push_control import command

    history = []
    if args.history and args.history.exists():
        with args.history.open() as f:
            for line in f:
                history.append(dict(role="user", content=json.loads(line)))
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        message = dict(role="user", content=text)
        messages = history + [message]
        if text.startswith("/pushsim "):
            answer = command(messages, text)
        else:
            answer = lesson(messages) or handle(messages) or prompt(text)
        if text.lower().startswith(
            ("learn labels:", "add labels:", "rules:", "links:")
        ):
            if args.history:
                with args.history.open("a") as f:
                    f.write(json.dumps(text) + "\n")
            history.append(message)
        print(
            answer or "Try a label lesson, a category question, rules or /pushsim.",
            flush=True,
        )


if __name__ == "__main__":
    main()
