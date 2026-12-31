"""Train the GSM8K tree scorer on the GSM8K train split (never on test)."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pyarrow.parquet as pq
from gsm_solver import train

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    rows = pq.read_table(os.path.join(HERE, "data", "gsm8k_train.parquet")).to_pylist()
    items = [(r["question"], float(r["answer"].split("####")[-1].strip().replace(",", ""))) for r in rows]
    t0 = time.time()
    model = train(items, epochs=epochs, K=K, log=lambda s: print("%6.0fs %s" % (time.time() - t0, s), flush=True))
    with open(os.path.join(HERE, "gsm_weights.json"), "w") as f:
        json.dump({"w": dict(model.w), "K": K, "epochs": epochs}, f)
    print("saved %d weights" % len(model.w))
