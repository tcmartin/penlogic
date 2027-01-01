"""Read explicit fields from tool history. Only tool-role messages supply values."""

import json, re
from decimal import Decimal
from reader import words


def fields(obj, path=(), depth=0):
    if depth > 5:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = re.sub(r"([a-z])([A-Z])", r"\1 \2", k)
            yield from fields(v, path + tuple(words(name)), depth + 1)
    elif isinstance(obj, list):
        for v in obj[:128]:
            yield from fields(v, path, depth + 1)
    elif path and type(obj) in (float, int, str) and len(str(obj)) <= 160:
        yield path, obj


def recall_tool(messages, q):
    if not re.search(r"\b(?:tool|results?|readings?|reports?|responses?)\b", q, re.I):
        return
    if not re.match(
        r"(?i)^(?:what|which|how much|compare|find|give|show|from|in|using|between|according)",
        q,
    ):
        return
    if re.search(
        r"\b(?:then|next|after that|finally|not|except|never|if|unless|multiply|divide|double|square|minus|plus|instead)\b|;",
        q,
        re.I,
    ):
        return
    tokens = words(q)
    text = " " + " ".join(tokens) + " "
    calls = {}
    logs = []
    for m in messages[:-1]:
        for call in m["tool_calls"] if isinstance(m.get("tool_calls"), list) else ():
            if (
                isinstance(call, dict)
                and isinstance(call.get("id"), str)
                and isinstance(call.get("function"), dict)
            ):
                calls[call["id"]] = call["function"].get("name", "")
        if m.get("role") != "tool":
            continue
        try:
            body = json.loads(m.get("content", ""))
            if (
                not isinstance(body, (list, dict))
                or isinstance(body, dict)
                and "error" in body
            ):
                continue
            name = m.get("name") or calls.get(m.get("tool_call_id"), "")
            if isinstance(name, str):
                logs.append((name, list(fields(body))))
        except (ValueError, TypeError, RecursionError):
            continue
    if not logs:
        return
    names = {
        name for name, _ in logs if name and " " + " ".join(words(name)) + " " in text
    }
    if len(names) == 1:
        logs = [r for r in logs if r[0] in names]
    if len({r[0] for r in logs}) > 1:
        return
    keys = set()
    for _, pairs in logs:
        for k, v in pairs:
            for n in range(1, len(k) + 1):
                if " " + " ".join(k[-n:]) + " " in text:
                    keys.add(k)
    if len(keys) != 1:
        return
    key = keys.pop()
    values = [[v for k, v in pairs if k == key] for name, pairs in logs]
    if any(len(v) != 1 for v in values):
        return
    data = [vs[0] for vs in values]
    indices = {
        "first": 0,
        "earliest": 0,
        "original": 0,
        "second": 1,
        "third": 2,
        "previous": -2,
        "last": -1,
        "latest": -1,
        "newest": -1,
        "most recent": -1,
    }
    chosen = [v for k, v in indices.items() if " " + k + " " in text]
    ops = [
        k
        for k in [
            "average",
            "mean",
            "sum",
            "total",
            "difference",
            "change",
            "changed",
            "compare",
            "highest",
            "lowest",
            "maximum",
            "minimum",
        ]
        if k in tokens and k not in key
    ]
    if len(ops) > 1:
        return
    if any(not -len(data) <= i < len(data) for i in chosen):
        return
    if chosen and len(chosen) > 1:
        data = [data[i] for i in chosen]
    elif len(chosen) == 1:
        if ops:
            return
        data = [data[chosen[0]]]
    if not ops:
        if len(data) != 1:
            return
        return " ".join(key).capitalize() + " = " + str(data[0])
    op = ops[0]
    if op == "compare":
        return " → ".join(map(str, data))
    if any(type(v) not in (int, float) for v in data):
        return
    nums = list(map(lambda v: Decimal(str(v)), data))
    if not all(x.is_finite() for x in nums):
        return
    if op in ("average", "mean"):
        answer = sum(nums) / len(nums)
    elif op in ("sum", "total"):
        answer = sum(nums)
    elif op in ("highest", "maximum"):
        answer = max(nums)
    elif op in ("lowest", "minimum"):
        answer = min(nums)
    elif len(nums) == 2:
        answer = nums[-1] - nums[0]
        if op == "difference":
            answer = abs(answer)
    else:
        return
    return format(answer, "f")
