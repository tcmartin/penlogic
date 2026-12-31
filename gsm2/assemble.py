"""Write the frozen model file.
usage: assemble.py OUT.json CONF.json KIND AGREE OPTS W1 [W2 ...]
KIND is 'plain' (confidence.py) or 'lexical' (confidence2.py); AGREE is 0/1 (all models must
give the same answer); OPTS is a comma list of solver options ('-' for none). Weight paths are
relative to the repo root; the first is the main model."""
import json, sys
out, conf, kind, agree, opts, ws = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:]
C = json.load(open(conf))
C["kind"] = kind
C["agree"] = agree == "1"
json.dump({"opts": [] if opts == "-" else opts.split(","), "weights": ws, "confidence": C}, open(out, "w"))
print("wrote", out)
