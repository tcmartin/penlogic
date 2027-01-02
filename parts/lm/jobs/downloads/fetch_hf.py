# usage: python3 -I fetch_hf.py REPO PATTERN DEST
import os, sys
from huggingface_hub import snapshot_download
repo, pat, dest = sys.argv[1], sys.argv[2], sys.argv[3]
p = snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=[pat] if pat != "*" else None,
                      local_dir=dest, token=os.environ.get("HF_TOKEN"), max_workers=4)
print("done", repo, pat, p)
