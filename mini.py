"""Tiny local interpreter for lessons, category rules and simulated pushing."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        help="Save procedures, lessons and rules as local plaintext and restore them on startup.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    os.environ["PENLOGIC_FOLD"] = str(root / "chat.plc")
    from weight_space import lesson, prompt
    from category_transfer import handle
    from push_control import command

    import procedures, sense_memory, practice

    os.environ["PENLOGIC_SKILLS"] = str(root / "skills")

    history = procedures.load(args.history)
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        message = dict(role="user", content=text)
        messages = history + [message]
        if text.startswith("/pushsim "):
            answer = command(messages, text)
        else:
            answer = (
                practice.handle(messages, text)
                or procedures.process(messages)
                or sense_memory.handle(messages)
                or lesson(messages)
                or handle(messages)
                or prompt(text)
            )
        procedures.save(args.history, text, answer)
        history.append(message)
        print(
            answer or "Try Teach, Apply, /sense, a label lesson, rules or /pushsim.",
            flush=True,
        )


if __name__ == "__main__":
    main()
