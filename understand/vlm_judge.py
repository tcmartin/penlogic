"""GPU, research only: Qwen3.5-0.8B (the neural baseline) picks one answer from a fixed list,
by the log-likelihood of each answer after the question. Used for
  imagenette: zero-shot class choice on the Imagenette val images (same 160px crops as ours, shown at 256px)
  gen:        which subject (12) and which setting (6) a generated image shows, for real-model and code-made images."""
import json, os, sys, time, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

M = "/srv/ai/models/Qwen3.5-0.8B"
proc = AutoProcessor.from_pretrained(M)
DEV = os.environ.get("DEV", "cuda")
model = AutoModelForImageTextToText.from_pretrained(M, torch_dtype=torch.bfloat16 if DEV == "cuda" else torch.float32, device_map=DEV).eval()

def prefix(question):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

@torch.no_grad()
def choose(img, question, options):
    """Returns the summed log-probability of each option's tokens."""
    pre = prefix(question)
    texts = [pre + o for o in options]
    ims = [img] * len(options)
    b = proc(text=texts, images=ims, return_tensors="pt", padding=True).to(DEV)
    plen = proc(text=[pre], images=[img], return_tensors="pt")["input_ids"].shape[1]
    logits = model(**b).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, b["input_ids"][:, 1:, None])[..., 0]
    mask = b["attention_mask"][:, 1:].clone()
    # padding side: count only the option tokens (positions >= plen-1 in unpadded sequences)
    out = []
    for k in range(len(options)):
        ids = b["attention_mask"][k]
        start = int((ids == 0).sum()) if proc.tokenizer.padding_side == "left" else 0
        L = int(ids.sum())
        out.append(float(lp[k, start + plen - 1:start + L - 1].sum()))
    return np.array(out)

if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    if mode == "imagenette":
        C = "/srv/ai/projects/nonneural-visual/cache"
        X = np.load(f"{C}/val_160.npy", mmap_mode="r"); y = np.load(f"{C}/val_y.npy").astype(int)
        names = ["tench (a fish)", "English springer (a dog)", "cassette player", "chain saw", "church", "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]
        q = "What is the main subject of this photo? Answer with one of: " + ", ".join(names) + "."
        n = int(sys.argv[2]) if len(sys.argv) > 2 else len(y)
        idx = np.random.default_rng(0).permutation(len(y))[:n]
        S = np.zeros((n, 10), np.float32)
        done = n
        for k, i in enumerate(idx):
            if time.time() - t0 > float(os.environ.get("BUDGET", 150)):
                done = k; break
            S[k] = choose(Image.fromarray(np.asarray(X[i])).resize((256, 256), Image.BICUBIC), q, names)
            if k % 500 == 0:
                print(k, round(time.time() - t0), "s", flush=True)
        S, idx, n = S[:done], idx[:done], done
        top1 = float((S.argmax(1) == y[idx]).mean()); top5 = float((np.argsort(-S, 1)[:, :5] == y[idx, None]).any(1).mean())
        np.save(f"{C}/qwen_scores.npy", S); np.save(f"{C}/qwen_idx.npy", idx)
        print(json.dumps({"model": "Qwen3.5-0.8B zero-shot", "n": n, "top1": round(top1, 4), "top5": round(top5, 4), "seconds": round(time.time() - t0)}), flush=True)
    elif mode == "gen":
        sys.path.insert(0, "/home/trevor/Projects/Research/nonneural-visual/generate")
        from prompts import SUBJECTS, SETTINGS
        res = {}
        for name in sys.argv[2:]:
            imgs = np.load(f"/srv/ai/projects/nonneural-visual/{name}/img.npy", mmap_mode="r")
            meta = json.load(open(f"/srv/ai/projects/nonneural-visual/{name}/meta.json"))
            subj = [s.replace("a ", "", 1).replace("an ", "", 1) for s in SUBJECTS]
            sett = [s for s in SETTINGS]
            rows = []
            for k, m in enumerate(meta):
                if os.environ.get("ONLY_TEST") and m.get("split") != "test":
                    continue
                im = Image.fromarray(np.asarray(imgs[k])).resize((256, 256), Image.BICUBIC)
                a = choose(im, "What is the main subject? Answer with one of: " + ", ".join(subj) + ".", subj)
                b = choose(im, "Where is it? Answer with one of: " + ", ".join(sett) + ".", sett)
                rows.append({"subject_ok": int(a.argmax() == m["subject"]), "setting_ok": int(b.argmax() == m["setting"]), "split": m.get("split", "")})
            json.dump(rows, open(f"/srv/ai/projects/nonneural-visual/{name}/judge.json", "w"))
            for sp in sorted({r["split"] for r in rows}):
                rr = [r for r in rows if r["split"] == sp]
                res[f"{name}:{sp}"] = {"n": len(rr), "subject_acc": round(np.mean([r["subject_ok"] for r in rr]), 3), "setting_acc": round(np.mean([r["setting_ok"] for r in rr]), 3)}
            print(json.dumps(res), flush=True)
