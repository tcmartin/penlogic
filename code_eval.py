from strategy_eval import evaluate

if __name__ == "__main__":
    for prune in (False, True):
        for label, w in [("unit", (1, 0)), ("trained", None)]:
            print(
                "prune",
                prune,
                label,
                evaluate("python", w, seed=92021, prune=prune),
                flush=True,
            )
