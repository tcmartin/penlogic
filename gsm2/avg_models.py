"""Average step models (parameter mixing). usage: avg_models.py OUT.json.gz IN1 IN2 ..."""
import sys, json, gzip, collections
acc = collections.defaultdict(float)
ins = sys.argv[2:]
for p in ins:
    for f, v in json.load(gzip.open(p, "rt"))["w"].items():
        acc[f] += v / len(ins)
json.dump({"w": dict(acc)}, gzip.open(sys.argv[1], "wt"))
print("averaged", len(ins), "models,", len(acc), "features")
