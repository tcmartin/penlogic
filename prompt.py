"""Adapted from the local baseline runner. Pass the upstream checkout as root."""

import re


def prompt(root, t, q, tok, mode="direct"):
    s = open(f"{root}/cot-prompts/{t}.txt").read().split("-----\n", 1)[-1].strip()
    if mode == "direct":  # same worked examples, answers only
        s = re.sub(
            r"A: Let's think step by step\..*?[Ss]o the answer is (.*?)\.?(?=\n\nQ:|\Z)",
            r"A: So the answer is \1.",
            s,
            flags=re.S,
        )
        u = f"{s}\n\nQ: {q}\nA:"
    elif mode == "cot":
        u = f"{s}\n\nQ: {q}\nA: Let's think step by step."
    else:
        u = f'{q}\n\nThink it through, then finish with "So the answer is X."'
    p = tok.apply_chat_template(
        [{"role": "user", "content": u}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=(mode == "think"),
    )
    return p + "So the answer is" if mode == "direct" else p
