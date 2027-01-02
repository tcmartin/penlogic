"""Render the JSON results into TABLES.md."""
import json, numpy as np
from common import OUT
J = lambda f: json.load(open(OUT + "/" + f))
b, h, l, c, a, d, n, cg = (J("baseline.json"), J("heads.json"), J("layers.json"), J("context_curve.json"),
                           J("attn_profile.json"), J("deltanet.json"), J("ngram_analysis.json"), J("context_gain.json"))
o = []
P = o.append
P("# Tables (Qwen3.5-0.8B, WikiText-103 validation, 64 windows x 1024 tokens unless noted)\n")
P("## 1. Baseline\n")
P(f"loss {b['loss_nats']:.3f} nats/token, perplexity {b['ppl']:.1f}, top-1 accuracy {b['top1_acc']:.3f}, mean entropy {b['mean_entropy']:.2f} nats, {b['n_targets']} targets.\n")
P("| position in window | loss | top-1 acc |\n|---|---|---|")
for r in b["by_position"]: P(f"| {r['pos_from']}-{r['pos_to'] - 1} | {r['loss']:.3f} | {r['acc']:.3f} |")
P("\n| target group | share | loss | top-1 acc |\n|---|---|---|---|")
for k, name in [("uni", "previous token seen earlier in window"), ("big", "previous 2 tokens (bigram) seen earlier"), ("tri", "previous 3 tokens seen earlier")]:
    P(f"| {name} | {b[k + '_repeat_frac']:.3f} | {b[k + '_repeat_loss']:.3f} | {b[k + '_repeat_acc']:.3f} |")
    P(f"| not: {name} | {1 - b[k + '_repeat_frac']:.3f} | {b[k + '_nonrepeat_loss']:.3f} | {b[k + '_nonrepeat_acc']:.3f} |")
P(f"| bigram seen and its last continuation = target (copy correct) | {b['big_repeat_frac'] * b['big_copy_correct_frac']:.3f} | {b['big_copy_correct_loss']:.3f} | {b['big_copy_correct_acc']:.3f} |")
P(f"| bigram seen but copy wrong | {b['big_repeat_frac'] * (1 - b['big_copy_correct_frac']):.3f} | {b['big_copy_wrong_loss']:.3f} | {b['big_copy_wrong_acc']:.3f} |")
P(f"\nAt bigram-repeat positions the model's argmax equals the copy prediction {b['big_model_argmax_equals_copy']:.3f} of the time; the copy prediction is right {b['big_copy_correct_frac']:.3f} of the time.\n")

P("## 2. Full-attention heads\n")
P("Induction score: attention from 2nd copy of a 128-token random sequence to the token after the earlier occurrence (32 sequences). "
  "Natural induction / duplicate scores: attention mass on the token after / on earlier copies of the current token, natural text, positions whose token occurred before. "
  "Prev-token: attention to position i-1 on natural text. Ablation: mean-ablate one head, 32 windows; deltas vs clean.\n")
P("| head | induction (random) | induction (natural) | duplicate (natural) | prev-token | attention within 4 tokens | d loss | d loss bigram-repeat | d loss non-repeat | d loss random 2nd copy |\n|---|---|---|---|---|---|---|---|---|---|")
cl = h["clean_32"]
rows = []
for li in ["3", "7", "11", "15", "19", "23"]:
    for hh in range(8):
        s = h["single_head"][f"L{li}H{hh}"]
        prof = a["profile"][li][hh]
        rows.append((h["induction_score"][li][hh], f"| L{li}H{hh} | {h['induction_score'][li][hh]:.2f} | {a['natural_induction_score'][li][hh]:.2f} | "
                     f"{a['duplicate_token_score'][li][hh]:.2f} | {h['prev_token_score_natural'][li][hh]:.2f} | {sum(prof[:3]):.2f} | "
                     f"{s['loss'] - cl['loss']:+.3f} | {s['loss_bigram_repeat'] - cl['loss_bigram_repeat']:+.3f} | {s['loss_nonrepeat'] - cl['loss_nonrepeat']:+.3f} | "
                     f"{s['syn_2nd_copy_loss'] - cl['syn_2nd_copy_loss']:+.3f} |"))
for _, r in sorted(rows, reverse=True): P(r)
cl64 = h["clean_64"]
P(f"\nCumulative mean-ablation of the top-k heads by random-sequence induction score (64 windows). Clean: loss {cl64['loss']:.3f}, random 2nd-copy loss {cl64['syn_2nd_copy_loss']:.3f} (1st copy {cl64['syn_1st_copy_loss']:.2f}).\n")
P("| k | loss | bigram-repeat loss | non-repeat loss | copy-correct loss | copy-correct acc | random 2nd copy loss |\n|---|---|---|---|---|---|---|")
P(f"| 0 | {cl64['loss']:.3f} | {cl64['loss_bigram_repeat']:.3f} | {cl64['loss_nonrepeat']:.3f} | {cl64['loss_copy_correct']:.3f} | {cl64['acc_copy_correct']:.3f} | {cl64['syn_2nd_copy_loss']:.3f} |")
for k, r in h["top_k_induction"].items():
    P(f"| {k} | {r['loss']:.3f} | {r['loss_bigram_repeat']:.3f} | {r['loss_nonrepeat']:.3f} | {r['loss_copy_correct']:.3f} | {r['acc_copy_correct']:.3f} | {r['syn_2nd_copy_loss']:.3f} |")
P("\nTop-k head order: " + ", ".join(h["top_k_induction"]["16"]["heads"]) + "\n")

P("## 2b. Whole-layer mean-ablation (32 windows)\n")
P(f"Clean: loss {l['clean_32']['loss']:.3f}, bigram-repeat {l['clean_32']['loss_bigram_repeat']:.3f}, non-repeat {l['clean_32']['loss_nonrepeat']:.3f}, random 2nd copy {l['clean_32']['syn_2nd_copy_loss']:.3f}.\n")
P("| layer | type | d loss (mixer) | d bigram-repeat (mixer) | d non-repeat (mixer) | random 2nd copy (mixer) | d loss (MLP) |\n|---|---|---|---|---|---|---|")
for li in range(24):
    mx, ml = l["mixer"][str(li)], l["mlp"][str(li)]
    typ = "attention" if li in [3, 7, 11, 15, 19, 23] else "DeltaNet"
    P(f"| {li} | {typ} | {mx['loss'] - l['clean_32']['loss']:+.3f} | {mx['loss_bigram_repeat'] - l['clean_32']['loss_bigram_repeat']:+.3f} | "
      f"{mx['loss_nonrepeat'] - l['clean_32']['loss_nonrepeat']:+.3f} | {mx['syn_2nd_copy_loss']:.3f} | {ml['loss'] - l['clean_32']['loss']:+.3f} |")
aa = l["all_attention_mixers"]
P(f"\nAll 6 attention mixers ablated together: loss {aa['loss']:.3f} ({aa['loss'] - l['clean_32']['loss']:+.3f}), bigram-repeat {aa['loss_bigram_repeat']:.3f}, non-repeat {aa['loss_nonrepeat']:.3f}, random 2nd copy {aa['syn_2nd_copy_loss']:.3f}.\n")

P("## 3. Context length (2048 targets: 32 per window, last 256 tokens of 1280-token windows)\n")
P("| context tokens | model loss | model acc | model loss, <\\|endoftext\\|> prepended |\n|---|---|---|---|")
for k, r in c.items():
    e = a["context_curve_eot_prefix"].get(k)
    P(f"| {k} | {r['loss']:.3f} | {r['acc']:.3f} | {e['loss']:.3f} |" if e else f"| {k} | {r['loss']:.3f} | {r['acc']:.3f} | - |")
P("\nSame targets, n-gram model (interpolated absolute discounting, WikiText-103 train counts): " +
  ", ".join(f"{k}: {v:.3f}" for k, v in n["context_curve_targets"]["ngram"].items()) + "\n")
P("Where the 256 -> 1024 gain comes from (same targets):\n")
P("| target group | share | loss @64 | loss @256 | loss @1024 | share of 256->1024 gain |\n|---|---|---|---|---|---|")
for k, r in cg.items():
    P(f"| {k} | {r['frac']:.3f} | {r['loss_c64']:.3f} | {r['loss_c256']:.3f} | {r['loss_c1024']:.3f} | {r['share_of_total_gain']:.2f} |")

P("\n## 4. N-gram comparison (targets p >= 4; tuned on even windows, reported on odd windows)\n")
P(f"Model loss {n['model_loss_eval']:.3f}, acc {n['model_acc_eval']:.3f}. N-gram loss by order: " + ", ".join(f"{k} {v:.3f}" for k, v in n["ngram_loss_eval"].items()) +
  ". N-gram backoff argmax accuracy: " + ", ".join(f"{k} {v:.3f}" for k, v in n["ngram_backoff_acc_eval"].items()) + ".\n")
P("Model argmax = n-gram backoff argmax: " + ", ".join(f"{k} {v:.3f}" for k, v in n["model_argmax_agrees_with_ngram_argmax"].items()) + ".\n")
for k in ["3", "5"]:
    r = n[f"disagree_order{k}"]
    P(f"Order {k}: they disagree on {r['frac']:.3f} of targets; there the model is right {r['model_right']:.3f}, the n-gram {r['ngram_right']:.3f}. When they agree, accuracy is {n[f'agree_order{k}_acc']:.3f}.\n")
for key, title in [("by_trigram_ctx_count", "previous-2-token context count in train"), ("by_5gram_ctx_count", "previous-4-token context count in train")]:
    P(f"\nBy {title}:\n")
    P("| count | share | model loss | model acc | trigram loss | 5-gram loss | trigram argmax acc | model agrees with trigram |\n|---|---|---|---|---|---|---|---|")
    for r in n[key]:
        P(f"| {r['ctx_count']} | {r['frac']:.3f} | {r['model_loss']:.3f} | {r['model_acc']:.3f} | {r['trigram_interp_loss']:.3f} | {r['5gram_interp_loss']:.3f} | {r['trigram_argmax_acc']:.3f} | {r['model_agrees_trigram']:.3f} |")
P("\nBy trigram confidence (share of the top continuation; contexts seen >= 10 times):\n")
P("| top share | share of targets | model loss | trigram loss | model acc | trigram acc | model agrees |\n|---|---|---|---|---|---|---|")
for r in n["by_trigram_confidence"]:
    P(f"| {r['conf']} | {r['frac']:.3f} | {r['model_loss']:.3f} | {r['trigram_loss']:.3f} | {r['model_acc']:.3f} | {r['trigram_acc']:.3f} | {r['model_agrees_trigram']:.3f} |")
P("\nBy longest in-window match (longest suffix of the context, up to 8 tokens, that occurred earlier in the window):\n")
P("| match length | share | copy top-1 right | mean copy P(target) | model loss | model acc | 5-gram loss |\n|---|---|---|---|---|---|---|")
for r in n["by_match_length"]:
    ct = "-" if r["copy_top_correct"] is None else f"{r['copy_top_correct']:.3f}"
    cp = "-" if r["copy_p_target_mean"] is None else f"{r['copy_p_target_mean']:.3f}"
    P(f"| {r['match_len']} | {r['frac']:.3f} | {ct} | {cp} | {r['model_loss']:.3f} | {r['model_acc']:.3f} | {r['5gram_loss']:.3f} |")
mx = n["mixture"]
P(f"\nCode mixture (5-gram + longest-match copy + unigram window cache): loss {mx['loss_eval']:.3f} vs 5-gram alone {mx['5gram_only_loss_eval']:.3f} vs model {mx['model_loss_eval']:.3f}. "
  f"Tuned copy weight by match length 1..8: {mx['copy_weight_by_match_len'][1:]}; unigram cache weight {mx['unigram_cache_weight']}.\n")
P(f"LLM mixed with the code mixture (weight {n['llm_plus_code_mixture']['lambda_code']} on code): loss {n['llm_plus_code_mixture']['loss_eval']:.3f}.\n")
P("| bucket | share | model loss | code mixture loss | gap | share of total gap |\n|---|---|---|---|---|---|")
for r in n["gap_by_bucket"]:
    P(f"| {r['bucket']} | {r['frac']:.3f} | {r['model_loss']:.3f} | {r['code_mixture_loss']:.3f} | {r['gap']:.3f} | {r['share_of_total_gap']:.2f} |")

P("\n## 5. Gated DeltaNet layers\n")
P("Conv taps: share of mean |weight| on [t-3, t-2, t-1, t] for query, key and value channels. Half-life = ln(0.5)/g tokens from the decay gate alone (median over 16k natural-text tokens); delta-rule overwriting makes real memory shorter.\n")
P("| layer | q taps | k taps | v taps | heads with half-life <2 / 2-20 / 20-200 / 200-2000 / >2000 | mean beta |\n|---|---|---|---|---|---|")
allhl = []
for li, r in d["layers"].items():
    hl = np.array(r["halflife_median_per_head"]); allhl += list(hl)
    cnt = [(hl < 2).sum(), ((hl >= 2) & (hl < 20)).sum(), ((hl >= 20) & (hl < 200)).sum(), ((hl >= 200) & (hl < 2000)).sum(), (hl >= 2000).sum()]
    f = lambda v: "/".join(f"{x:.2f}" for x in v)
    P(f"| {li} | {f(r['conv_tap_share_q'])} | {f(r['conv_tap_share_k'])} | {f(r['conv_tap_share_v'])} | {' / '.join(map(str, cnt))} | {np.mean(r['beta_mean_per_head']):.2f} |")
allhl = np.array(allhl)
P(f"\nAll {len(allhl)} DeltaNet heads: half-life <2: {(allhl < 2).sum()}, 2-20: {((allhl >= 2) & (allhl < 20)).sum()}, 20-200: {((allhl >= 20) & (allhl < 200)).sum()}, 200-2000: {((allhl >= 200) & (allhl < 2000)).sum()}, >2000: {(allhl >= 2000).sum()}.")
open(OUT + "/TABLES.md", "w").write("\n".join(o) + "\n")
print("\n".join(o))
