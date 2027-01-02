"""Right / wrong / refused and the +1/-2/0 score of a passage-confidence model applied to a feature dump.
usage: utility_from_dump.py model.json dump.jsonl n_questions     Prints counts only."""
import sys, json, math
W = json.load(open(sys.argv[1]))
rows = [json.loads(l) for l in open(sys.argv[2])]
n = int(sys.argv[3])
ans = [r for r in rows if 1 / (1 + math.exp(-max(-30, min(30, sum(W.get(k, 0.0) * v for k, v in r["f"].items()))))) > 2 / 3]
right = sum(r["right"] for r in ans)
wrong = len(ans) - right
print("%s: right %d, wrong %d, refused %d of %d; score %d" % (sys.argv[1].split("/")[-1], right, wrong, n - len(ans), n, right - 2 * wrong))
