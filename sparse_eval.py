from sparse_school import AdaptiveSchool
from train_explorer import warehouse, random_machine, dispatch, equivalent, follow
from trace_school import School


def main():
    for task in [warehouse, random_machine, dispatch]:
        for method in [School, AdaptiveSchool]:
            actions = correct = queries = 0
            for seed in range(19542, 19554):
                world = task(seed)
                learner = method(tuple(world[0]), lambda x: follow(world, x)[1])
                model = learner.learn(seed)
                actions += learner.steps
                queries += getattr(learner, "calls", len(learner.traces))
                correct += equivalent(world, model)
            print(
                task.__name__,
                method.__name__,
                "equivalent",
                correct,
                "of 12 actions",
                actions,
                "calls",
                queries,
                flush=True,
            )


if __name__ == "__main__":
    main()
