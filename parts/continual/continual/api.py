"""ContinualSystem: the stream interface (CONTRACT.md).

    S = ContinualSystem(workdir, mode="full")     # "baseline" | "library" | "weights" | "full"
    a = S.observe(examples, query, domain="lists")   # answer now and store the episode (fast system)
    S.add_dev(examples, query, answer, domain="lists")
    report = S.sleep()                               # consolidation + replay gate (slow system)
    a = S.solve(examples, query, domain="lists")     # answer, store nothing

Everything learned lives under workdir: episodes.jsonl, dev.jsonl (append-only, hash-chained), library/
(entries.jsonl append-only, versions/vNNN.json immutable, HEAD), weights/ (sufficient statistics per version),
sleeps.jsonl (every consolidation attempt with its gate report).
"""
import json
import os
import time

from . import consolidate as K
from .engine import Engine, Answer, freeze, thaw
from .library import Library, Version
from .store import EpisodeStore, DevStore, AppendOnlyLog, plain

MODES = ("baseline", "library", "weights", "full")


class ContinualSystem:
    def __init__(self, workdir, mode="full", budget_s=None, rewake=True, verbose=False, synth=True, synth_budget=900.0,
                 synth_max=24, repmem=True, deep_rewake=False, grow=True):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.workdir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.store = EpisodeStore(os.path.join(workdir, "episodes.jsonl"))
        self.dev = DevStore(os.path.join(workdir, "dev.jsonl"))
        self.sleeps = AppendOnlyLog(os.path.join(workdir, "sleeps.jsonl"))
        self.lib = Library(os.path.join(workdir, "library"))
        self.engine = Engine(budget_s=budget_s or float(os.environ.get("CONTINUAL_BUDGET", "40")))
        # freeze-3: the slow system spends more compute than wake on the episodes wake refused (3x the time, 3x the
        # state table, a wider beam). Wake stays fast; what sleep finds is verified by leave-one-out like any episode.
        self.deep = Engine(budget_s=3 * self.engine.budget_s, max_states=12000, beam=150)
        self.rewake = rewake
        self.synth, self.synth_budget, self.synth_max = synth, synth_budget, synth_max
        self.repmem = repmem
        # round 2: the 3x-compute re-search (freeze-3) verified 7 episodes in 6 dev sleeps and 0 of 108 on stream 2,
        # at icl-freeze-5 speeds it costs ~40 min per sleep; re-wake now uses the wake budget (synthesis is the
        # discovery step)
        self.deep_rewake = deep_rewake
        self.grow = grow
        self.verbose = verbose
        self.version = self.lib.head()
        if self.version is None:
            self.version = Version(self.lib, "v000", note="empty library")
            self.lib.save_version(self.version)
        self.weights = None
        if mode in ("weights", "full"):
            from .weights import WeightState
            self.weights = WeightState(os.path.join(workdir, "weights"), self.version.weights)
        self._cache = {}
        self.stage = len(self.sleeps) + 1

    # ------------------------------------------------------------ wake
    def _solve(self, examples, query, version=None, weights=None, use_cache=True, domain=None):
        version = version or self.version
        weights = weights if weights is not None else self.weights
        uses_lib = self.mode in ("library", "full")
        wkey = weights.vid if weights is not None else None
        key = (version.vid if uses_lib else None, wkey, K.episode_key(plain(examples), plain(query)))
        if use_cache and key in self._cache:
            return self._cache[key]
        if weights is not None:
            a, sec = self.engine.solve(version if uses_lib else None, examples, query, extra=weights.fitters(), extra_key=weights.vid)
            a = weights.check(a, examples, query, domain)
        else:
            a, sec = self.engine.solve(version if uses_lib else None, examples, query)
        self._cache[key] = (a, sec)
        if len(self._cache) > 20000:
            self._cache.clear()
        return a, sec

    def observe(self, examples, query, domain=None, source="stream", text=None):
        ex = [(x, y) for x, y in examples]
        a, sec = self._solve(ex, query, domain=domain)
        self.store.add(ex, query, a, domain=domain, source=source, stage=self.stage,
                       lib_version=self.version.vid, seconds=round(sec, 3), text=text)
        return a

    def solve(self, examples, query, domain=None):
        a, _ = self._solve([(x, y) for x, y in examples], query, domain=domain)
        return a

    def add_dev(self, examples, query, answer, domain=None):
        self.dev.add([(x, y) for x, y in examples], query, answer, domain=domain, stage=self.stage)

    # ------------------------------------------------------------ sleep
    def replay_items(self):
        """Held-back stored episodes (one leave-one-out task each: the last example becomes the query, its output
        the known answer), up to REPLAY_PER_DOMAIN per domain, plus every dev task."""
        items = []
        by = {}
        for r in self.store:
            if not K.held_back(r) or len(r["examples"]) < 3 or r.get("source") != "stream":
                continue
            by.setdefault(r.get("domain"), []).append(r)
        for dom, rs in sorted(by.items(), key=lambda kv: str(kv[0])):
            rs = sorted(rs, key=lambda r: K.episode_key(r["examples"], r["query"]))[:K.REPLAY_PER_DOMAIN]
            for r in rs:
                ex = [tuple(p) for p in r["examples"]]
                items.append({"domain": dom, "examples": ex[:-1], "query": ex[-1][0], "answer": ex[-1][1], "src": "replay"})
        for d in self.dev:
            items.append({"domain": d.get("domain"), "examples": [tuple(p) for p in d["examples"]], "query": d["query"],
                          "answer": d["answer"], "src": "dev"})
        return items

    def evaluate(self, items, version, weights=None, use_cache=True):
        out = []
        for it in items:
            a, sec = self._solve(it["examples"], it["query"], version=version, weights=weights, domain=it["domain"],
                                 use_cache=use_cache)
            ok = (not a.refused) and a.answer is not None and plain(freeze(a.answer)) == plain(freeze(it["answer"]))
            wrong = (not a.refused) and a.answer is not None and not ok
            out.append({"domain": it["domain"], "src": it["src"], "ok": ok, "wrong": wrong, "program": a.program or "",
                        "sec": round(sec, 2)})
        return out

    @staticmethod
    def gate_compare(old, new):
        """Per domain: right answers must not drop, wrong answers must not rise, and right - 2 x wrong must not drop
        (wrong answers count double: a bigger library makes coincidental fits likelier). Any item that becomes
        wrong is reported in `bad` even when the totals pass, so its entries can be removed.
        Returns (passed, report, bad items, gain)."""
        rep, bad = {}, []
        doms = sorted({o["domain"] for o in old}, key=str)
        passed = True
        for d in doms:
            io = [i for i, o in enumerate(old) if o["domain"] == d]
            ro, rn = sum(old[i]["ok"] for i in io), sum(new[i]["ok"] for i in io)
            wo, wn = sum(old[i]["wrong"] for i in io), sum(new[i]["wrong"] for i in io)
            rep[str(d)] = {"n": len(io), "right": [ro, rn], "wrong": [wo, wn]}
            if rn < ro or wn > wo or (rn - 2 * wn) < (ro - 2 * wo):
                passed = False
            for i in io:
                if (old[i]["ok"] and not new[i]["ok"]) or (new[i]["wrong"] and not old[i]["wrong"]):
                    bad.append(i)
        gain = sum(n["ok"] for n in new) - sum(o["ok"] for o in old)
        return passed, rep, bad, gain

    def sleep(self, commit=True):
        """Consolidate. commit=False (two-phase, for hosts with their own checks): the gated candidate is saved under
        library/versions but HEAD stays; call commit(report["candidate"]) after the host's own gate passes."""
        t0 = time.time()
        stage = self.stage
        self.stage += 1
        if self.mode == "baseline":
            self.sleeps.append({"stage": stage, "mode": self.mode, "committed": False, "note": "baseline: no consolidation"})
            return {"committed": False}
        report = {"stage": stage, "mode": self.mode, "from": self.version.vid}
        items = self.replay_items()
        cur_weights = self.weights
        prof = {}
        _t = time.time()
        old = self.evaluate(items, self.version, cur_weights)
        prof["gate_old"] = round(time.time() - _t, 1)
        report["replay_items"] = len(items)
        cand_version = self.version
        new_weights = cur_weights
        if self.mode in ("library", "full"):
            _t = time.time()
            cand_version, info = self._library_candidate(stage)
            prof["candidate_total"] = round(time.time() - _t, 1)
            prof.update({k: v for k, v in info.items() if k.startswith("t_")})
            report["library"] = info
        if self.weights is not None:
            new_weights = self.weights.consolidate(self.store, self.dev, self, cand_version)
            report["weights"] = new_weights.summary()
        attempts = []
        committed = False
        dropped = set()
        tried_priors = tried_weights = False
        for attempt in range(8):
            _t = time.time()
            new = self.evaluate(items, cand_version, new_weights)
            prof["gate_new_%d" % attempt] = round(time.time() - _t, 1)
            passed, rep, bad, gain = self.gate_compare(old, new)
            attempts.append({"vid": cand_version.vid, "weights": getattr(new_weights, "vid", None), "passed": passed,
                             "gain": gain, "domains": rep, "n_active": len(cand_version.active),
                             "regressions": [{"i": i, "old": old[i]["program"], "new": new[i]["program"]} for i in bad][:10]})
            if not passed:
                # the search is anytime (wall-clock budget) and the machine is shared, so a regression can be timing
                # noise: re-run each regressed item twice for both versions, uncached, and keep the majority
                for i in bad:
                    it = items[i]
                    for vv, ww, res in ((self.version, cur_weights, old), (cand_version, new_weights, new)):
                        runs = [res[i]] + self.evaluate([it], vv, ww, use_cache=False) * 1 + self.evaluate([it], vv, ww, use_cache=False)
                        res[i] = dict(res[i], ok=sum(r["ok"] for r in runs) >= 2, wrong=sum(r["wrong"] for r in runs) >= 2)
                passed, rep, bad, gain = self.gate_compare(old, new)
                attempts[-1].update({"passed_after_recheck": passed, "domains_recheck": rep})
            new_wrong = [i for i in bad if new[i]["wrong"] and not old[i]["wrong"]]
            if passed and new_wrong and not getattr(self, "_pruned_wrong", False):
                # passed on totals, but some item became wrong: remove the entries its program used and try once more;
                # keep whichever version scores better (right - 2 x wrong), preferring the pruned one on ties
                culprits = set()
                for i in new_wrong:
                    culprits |= K.ops_in(new[i]["program"])
                culprits -= set(self.version.active)
                culprits -= dropped
                if culprits:
                    self._pruned_wrong = True
                    prev = (cand_version, new, new_weights)
                    dropped |= culprits
                    trial = self._rebuild(cand_version, exclude=dropped, stage=stage, attempt=attempt + 1, keep_priors=tried_priors)
                    tnew = self.evaluate(items, trial, new_weights)
                    tp, trep, tbad, tgain = self.gate_compare(old, tnew)
                    score = lambda res: sum(r["ok"] for r in res) - 2 * sum(r["wrong"] for r in res)
                    attempts.append({"vid": trial.vid, "weights": getattr(new_weights, "vid", None), "passed": tp,
                                     "gain": tgain, "domains": trep, "n_active": len(trial.active),
                                     "note": "pruned entries behind a new wrong answer"})
                    if tp and score(tnew) >= score(new):
                        cand_version = trial
                    self._pruned_wrong = False
            if passed:
                committed = True
                break
            # roll back the parts the regressions used, then retry
            culprits = set()
            for i in bad:
                culprits |= K.ops_in(new[i]["program"])
            culprits -= set(self.version.active)
            culprits -= dropped
            if culprits:
                dropped |= culprits
                cand_version = self._rebuild(cand_version, exclude=dropped, stage=stage, attempt=attempt + 1, keep_priors=tried_priors)
                continue
            if new_weights is not cur_weights and not tried_weights:
                tried_weights = True
                new_weights = cur_weights  # the weights update is the remaining suspect: roll it back
                continue
            if cand_version is not self.version and not tried_priors:
                tried_priors = True  # keep the entries, drop the prior changes
                cand_version = self._rebuild(cand_version, exclude=dropped, stage=stage, attempt=attempt + 1, keep_priors=True)
                continue
            break
        report["attempts"] = attempts
        report["committed"] = committed
        if committed and not commit and cand_version is not self.version:
            cand_version.gate = {"stage": stage, "attempts": len(attempts), "items": len(items), "pending": True}
            self.lib.save_version(cand_version, head=False)
            report["candidate"] = cand_version.vid
            committed = False
            report["committed"] = False
        if committed:
            if cand_version is not self.version:
                if new_weights is not None:
                    cand_version.weights = new_weights.ref()
                cand_version.gate = {"stage": stage, "attempts": len(attempts), "items": len(items)}
                self.lib.save_version(cand_version)
                self.version = cand_version
            if new_weights is not None and new_weights is not cur_weights:
                new_weights.commit()
                self.weights = new_weights
        report["to"] = self.version.vid
        report["seconds"] = round(time.time() - t0, 1)
        report["profile"] = prof
        self.sleeps.append(report)
        if self.verbose:
            print(json.dumps(report)[:2000], flush=True)
        return report

    def commit(self, vid):
        """Second phase of sleep(commit=False): make a saved candidate the live version."""
        v = self.lib.load_version(vid)
        self.lib.set_head(vid)
        self.version = v
        self.sleeps.append({"stage": self.stage - 1, "mode": self.mode, "committed": True, "to": vid, "note": "host commit"})
        return v

    # ------------------------------------------------------------ library candidates
    def _library_candidate(self, stage):
        lib, cur = self.lib, self.version
        progs = K.programs_of(list(self.store), lib)
        cands = K.candidates(progs, lib, cur)
        info = {"verified_programs": len(progs), "candidates": len(cands)}
        # single ops that recur in verified programs are lifted to other domains too (not activated themselves)
        uses, udoms = K.single_op_uses(progs, lib)
        transfer = K.transfer_counts(list(self.store), lib)
        lifted = []
        new_entries = []
        for c in cands:
            new_entries.append(lib.add_entry(c))
        for p, u in uses.items():
            if u >= K.MIN_SUPPORT and not p.startswith("lib:"):
                k = lib.registry[p][0]
                e = lib.add_entry({"parts": [p], "fit": None, "home": k, "carrier": None, "template": None,
                                   "origin": {"support": u, "domains": sorted(d for d in udoms[p] if d), "single_op": True}})
                for l in K.lift(e, lib, transfer):
                    l["origin"]["gain"] = round(u * 1.0, 2)
                    lifted.append(lib.add_entry(l))
        for e in new_entries:
            for l in K.lift(e, lib, transfer):
                l["origin"]["gain"] = round(e["origin"].get("gain", 1) * l["origin"]["p_transfer"], 2)
                lifted.append(lib.add_entry(l))
        self._transfer = transfer
        self._pool = [e["id"] for e in new_entries + lifted]
        info["new_entries"] = len(new_entries)
        info["lifted"] = len(lifted)
        # round 2: synthesis of new primitives over the refused episodes (all stages so far, held-back excluded)
        if self.synth:
            _t0 = time.time()
            synth_entries = self._synthesize(stage, info)
            info["t_synth"] = round(time.time() - _t0, 1)
            self._pool += [e["id"] for e in synth_entries if e["id"] not in self._pool]
        v = self._rebuild(cur, exclude=set(), stage=stage, attempt=0)
        _t0 = time.time()
        if self.rewake:
            # DreamCoder's wake phase again, offline: refused episodes of this stage, re-solved with the candidate
            n_new = 0
            for r in list(self.store):
                if r.get("source") != "stream" or r.get("stage") != stage or r.get("verified") or K.held_back(r):
                    continue
                ex = [tuple(p) for p in r["examples"]]
                a, sec = (self.deep if self.deep_rewake else self.engine).solve(v, ex, r["query"])
                row = self.store.add(ex, r["query"], a, domain=r.get("domain"), source="rewake", stage=stage,
                                     lib_version=v.vid, seconds=round(sec, 3))
                n_new += bool(row["verified"])
            info["rewake_verified"] = n_new
            info["t_rewake"] = round(time.time() - _t0, 1)
            if n_new:
                return self._library_candidate_round2(stage, info)
        info["active"] = len(v.active)
        info["repmem"] = getattr(self, "_rep_info", None)
        info["t_repmem_cum"] = round(getattr(self, "_rep_time", 0.0), 1)
        return v, info

    def _synthesize(self, stage, info):
        """Search the sequence grammar (continual.synth) over refused stream episodes; a spec that solves at least
        two of them (leave-one-out for fitted constants) becomes a library entry, plus its lifts to other domains."""
        import json as _json
        from . import synth as SY
        lib = self.lib
        verified_keys = {K.episode_key(r["examples"], r["query"]) for r in self.store if r.get("verified")}
        eps = []
        for r in self.store:
            if r.get("source") != "stream" or K.held_back(r):
                continue
            if K.episode_key(r["examples"], r["query"]) in verified_keys:
                continue
            eps.append(r)
        # round 3: the grammar grows. Combinators over the current argument pool (grammar specs, icl list/num ops,
        # plain library entries) plus one-slot variants and compositions of specs accepted by earlier sleeps
        lib.ensure_resolve()
        base_list = [n for n, v in lib.registry.items() if v[0] == "list" and n.startswith("list:")]
        base_int = [n for n, v in lib.registry.items() if v[0] == "int" and n.startswith("num:")]
        lib_names = ["lib:" + eid for eid in self.version.active
                     if lib.entries[eid].get("home") == "list" and not lib.entries[eid].get("carrier")
                     and not lib.entries[eid].get("fit") and not lib.entries[eid].get("template")]
        accepted = []
        for eid in self.version.active:
            e = lib.entries[eid]
            for part in (e.get("parts") or []) + [e.get("fit") or ""]:
                if part.startswith("synth:"):
                    sp = _json.loads(part[6:])
                    if sp not in accepted:
                        accepted.append(sp)
        extra = SY.proposals(base_list, base_int, lib_names, accepted) if self.grow else []
        found = SY.synthesize(eps, time_budget=self.synth_budget, log=(print if self.verbose else None), extra=extra)
        info["grammar_proposals"] = len(extra)
        info["grammar_accepted_before"] = len(accepted)
        out = []
        transfer = getattr(self, "_transfer", {})
        for spec, view, solved in found[:self.synth_max]:
            doms = sorted({str(eps[i].get("domain")) for i in solved})
            origin = {"support": len(solved), "domains": doms, "synth": True, "view": view,
                      "gain": round(8.0 * len(solved), 2)}
            name = "synth:" + _json.dumps(spec, sort_keys=True)
            if SY.is_fitted(spec):
                tk = SY.views()[view][2]
                e = lib.add_entry({"parts": [], "fit": name, "home": tk, "carrier": None, "template": None,
                                   "view": view, "origin": origin})
                out.append(e)
                continue
            base = lib.add_entry({"parts": [name], "fit": None, "home": "list", "carrier": None, "template": None,
                                  "origin": origin})
            out.append(base)
            if view != "list":
                out.append(lib.add_entry({"parts": [name], "fit": None, "home": "list", "carrier": view, "template": None,
                                          "source": base["id"], "origin": dict(origin, lifted_from=base["id"], carrier=view)}))
            for l in K.lift(base, lib, transfer):
                l["origin"]["gain"] = round(origin["gain"] * l["origin"]["p_transfer"], 2)
                out.append(lib.add_entry(l))
        info["synth_candidates"] = len(found)
        info["synth_entries"] = len(out)
        info["synth_refused_episodes"] = len(eps)
        solved_by_grammar = {i for _, _, s in found for i in s}
        out += self._synthesize_code([e for i, e in enumerate(eps) if i not in solved_by_grammar], eps, info)
        return out

    def _synthesize_code(self, todo, eps, info, max_eps=12):
        """Unified tree only (CONTINUAL_CODE_SYNTH != 0): parts/code's statement-sequence search (loops, accumulators,
        dict patterns, helpers, branches) over refused list episodes the grammar didn't solve, with the request's
        wording as its description when the episode has one. A program becomes an entry only if it solves at least
        two refused episodes (MIN_EPISODES); lifts and the replay gate then treat it like any other entry."""
        import json as _json, subprocess
        from . import synth as SY
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        script, py = os.path.join(root, "core", "synth_code.py"), os.path.join(root, "parts", "code", ".venv", "bin", "python")
        info["code_synth_episodes"] = info["code_synth_programs"] = info["code_synth_entries"] = 0
        if os.environ.get("CONTINUAL_CODE_SYNTH", "1") == "0" or not (os.path.exists(script) and os.path.exists(py)):
            return []
        todo = [e for e in todo if len(e["examples"]) >= 3 and all(isinstance(x, (list, tuple)) and not any(
            isinstance(v, (list, tuple)) for v in x) for x, _ in e["examples"])][:max_eps]
        if not todo:
            return []
        try:
            p = subprocess.run([py, script], input=_json.dumps([{"examples": e["examples"], "text": e.get("text", "")} for e in todo]),
                               capture_output=True, text=True, timeout=60 + 15 * len(todo))
            progs = _json.loads(p.stdout or "[]")
        except (subprocess.TimeoutExpired, ValueError, OSError):
            progs = []
        from .library import code_fn
        from .engine import freeze
        lib, out, seen = self.lib, [], set()
        for src in {s for ps in progs for s in ps}:
            fn = code_fn(src)
            solved = [i for i, e in enumerate(eps)
                      if all(fn(freeze(x)) == freeze(y) for x, y in e["examples"]) and fn(freeze(e["query"])) is not None]
            if len(solved) < SY.MIN_EPISODES:
                continue
            sig = tuple(solved)
            if sig in seen:
                continue
            seen.add(sig)
            origin = {"support": len(solved), "domains": sorted({str(eps[i].get("domain")) for i in solved}),
                      "synth": "stmt9", "gain": round(8.0 * len(solved), 2)}
            base = lib.add_entry({"parts": ["code:" + src], "fit": None, "home": "list", "carrier": None, "template": None,
                                  "origin": origin})
            out.append(base)
            for l in K.lift(base, lib, getattr(self, "_transfer", {})):
                l["origin"]["gain"] = round(origin["gain"] * l["origin"]["p_transfer"], 2)
                out.append(lib.add_entry(l))
        info["code_synth_episodes"] = len(todo)
        info["code_synth_programs"] = len({s for ps in progs for s in ps})
        info["code_synth_entries"] = len(out)
        return out

    def _library_candidate_round2(self, stage, info):
        lib, cur = self.lib, self.version
        progs = K.programs_of(list(self.store), lib)
        cands = K.candidates(progs, lib, cur)
        transfer = getattr(self, "_transfer", {})
        extra = []
        for c in cands:
            e = lib.add_entry(c)
            if e["id"] not in self._pool:
                extra.append(e)
                for l in K.lift(e, lib, transfer):
                    l["origin"]["gain"] = round(e["origin"].get("gain", 1) * l["origin"]["p_transfer"], 2)
                    extra.append(lib.add_entry(l))
        self._pool += [e["id"] for e in extra if e["id"] not in self._pool]
        info["rewake_new_entries"] = len(extra)
        v = self._rebuild(cur, exclude=set(), stage=stage, attempt=0)
        info["active"] = len(v.active)
        return v, info

    def _rebuild(self, base, exclude, stage, attempt, keep_priors=False):
        lib, cur = self.lib, self.version
        pool = [eid for eid in self._pool if eid not in exclude]
        born = dict(cur.counts.get("born", {}))
        # freeze-2: entries are not pruned for being unused. On blind stream 1, freeze-1 pruned a list op lifted to
        # digits ("odd positions") after 30 number tasks that didn't need it, and then failed the later number task
        # that did. Entries leave the active set only when (a) they were behind a new wrong replay answer (the
        # gate's culprit removal) or (b) the size cap is reached, lowest description-length gain first.
        active = [eid for eid in cur.active if eid not in exclude]
        ranked = sorted(pool, key=lambda eid: -lib.entries[eid]["origin"].get("gain", 0))
        size = sum(len(lib.names(lib.entries[e])) for e in active)
        if size > K.MAX_ACTIVE:
            keep = sorted(active, key=lambda eid: -lib.entries[eid]["origin"].get("gain", 0))
            active, size = [], 0
            for eid in keep:
                n = len(lib.names(lib.entries[eid]))
                if size + n <= K.MAX_ACTIVE:
                    active.append(eid)
                    size += n
        for eid in ranked:
            if eid in active:
                continue
            n = len(lib.names(lib.entries[eid]))
            if size + n > K.MAX_ACTIVE:
                continue
            # an entry that adds nothing new (a lifted op equal to a base op on probes) is still allowed: the gate decides
            active.append(eid)
            size += n
            born.setdefault(eid, stage)
        progs = K.programs_of(list(self.store), lib)
        costs, bits = K.priors(progs, lib, active, getattr(self, "_transfer", {}))
        if keep_priors:
            costs = dict(cur.costs)
            bits = {k: v for k, v in bits.items() if k.startswith(("lib:", "fit:lib:"))}
            bits.update({k: v for k, v in cur.bits.items() if not k.startswith(("lib:", "fit:lib:"))})
        vid = "v%03d-s%d-a%d" % (int(cur.vid[1:4]) + 1, stage, attempt)
        born = {k: v for k, v in born.items() if k in active}
        v = Version(lib, vid, parent=cur.vid, active=active, costs=costs, bits=bits,
                    counts={"verified_programs": len(progs), "stage": stage, "born": born}, weights=cur.weights,
                    rep=self._timed_rep(stage) if self.repmem else cur.rep)
        for i, c in enumerate(v.rep_clusters()):
            v.bits.setdefault("fit:rep%d" % i, 8.0)
        return v

    def _timed_rep(self, stage):
        _t = time.time()
        r = self._rep_file(stage)
        self._rep_time = getattr(self, "_rep_time", 0.0) + time.time() - _t
        return r

    def _rep_file(self, stage):
        """Round 2: consolidated in-context ridge fits (continual.repweights) from every non-held-back stream
        episode, rebuilt from the store at each sleep (exact sums, so rebuilding equals updating)."""
        import pickle
        if getattr(self, "_rep_cache", (None,))[0] == (stage, len(self.store)):
            return self._rep_cache[1]
        from .repweights import RepMemory
        # incremental: episodes are added in store order, so this equals a rebuild (round 3: it was rebuilt from
        # the whole store at every sleep, computing grid-cell features of every stored grid episode again)
        if getattr(self, "_repmem", None) is None:
            self._repmem, self._repmem_n = RepMemory(), 0
        M = self._repmem
        rows = list(self.store)
        for r in rows[self._repmem_n:]:
            if r.get("source") != "stream" or K.held_back(r) or len(r["examples"]) < 2:
                continue
            M.add_episode([tuple(p) for p in r["examples"]])
        self._repmem_n = len(rows)
        good = M.validated()[:10]
        os.makedirs(os.path.join(self.lib.root, "rep"), exist_ok=True)
        name = "rep-s%d-n%d.pkl" % (stage, len(self.store))
        with open(os.path.join(self.lib.root, "rep", name), "wb") as f:
            pickle.dump(good, f)
        self._rep_cache = ((stage, len(self.store)), name if good else None)
        self._rep_info = {"clusters": len(M.clusters), "validated": len(good),
                          "episodes_in_validated": sum(len(c["episodes"]) for c in good)}
        return self._rep_cache[1]
