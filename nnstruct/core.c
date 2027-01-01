// Hashed averaged-perceptron core for the tagger and the arc-hybrid parser.
// Python owns all memory (numpy arrays); these functions only compute.
// Build: gcc -O3 -march=native -shared -fPIC -o _core.so core.c
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

typedef uint64_t u64;

static inline u64 fin(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
static inline u64 mix(u64 h, u64 v) { return fin(h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2))); }

typedef struct {
    float *w;        // weights, size mask+1+nclass
    double *u;       // averaging accumulators (NULL at inference)
    u64 mask;
    int nclass;
    long long *c;    // instance counter
} Model;

static inline void score(const Model *m, const u64 *f, int nf, float *out) {
    int K = m->nclass;
    for (int k = 0; k < K; k++) out[k] = 0.f;
    for (int i = 0; i < nf; i++) {
        const float *row = m->w + (fin(f[i]) & m->mask);
        for (int k = 0; k < K; k++) out[k] += row[k];
    }
}
static inline void update(Model *m, const u64 *f, int nf, int cls, float d) {
    double cd = (double)(*m->c) * d;
    for (int i = 0; i < nf; i++) {
        u64 b = (fin(f[i]) & m->mask) + cls;
        m->w[b] += d; m->u[b] += cd;
    }
}

// ---------------------------------------------------------------- tagger
// S: static feature hashes, K per token. Dynamic features use the two previous tags and
// static slots 1 (word) and 2 (suffix). R: optional right-context tags (first-pass
// predictions, -1 when absent); used when use_right != 0.
#define TAG_MAXF 96
static int tag_feats(const u64 *S, int K, int t, int t0, const int *tags, const int *R, int use_right, int n, u64 *f) {
    int nf = 0;
    for (int k = 0; k < K; k++) if (S[(long)t * K + k]) f[nf++] = S[(long)t * K + k];
    int p1 = t > t0 ? tags[t - 1] : -1, p2 = t > t0 + 1 ? tags[t - 2] : -2;
    u64 w = S[(long)t * K + 1], sfx = S[(long)t * K + 2];
    f[nf++] = mix(1001, p1);
    f[nf++] = mix(mix(1002, p1), p2);
    f[nf++] = mix(mix(1003, p1), w);
    f[nf++] = mix(mix(1004, p1), sfx);
    f[nf++] = mix(1005, p2);
    if (use_right) {
        int r1 = t + 1 < n ? R[t + 1] : -1, r2 = t + 2 < n ? R[t + 2] : -2;
        f[nf++] = mix(1006, r1);
        f[nf++] = mix(mix(1007, r1), r2);
        f[nf++] = mix(mix(1008, r1), w);
        f[nf++] = mix(mix(mix(1009, p1), r1), 0);
    }
    return nf;
}

// One pass over sentences (in the given order). gold==NULL means predict only.
// Returns number of correct tags (when gold given). pred receives predictions.
long tagger_pass(float *w, double *u, long long *c, u64 mask, int nclass,
                 const u64 *S, int K, const int *starts, const int *order, int nsent,
                 const int *gold, int *pred, const int *R, int use_right, const uint8_t *allowed) {
    Model m = {w, u, mask, nclass, c};
    u64 f[TAG_MAXF + 16];
    float *sc = malloc(sizeof(float) * nclass);
    long correct = 0;
    for (int si = 0; si < nsent; si++) {
        int s = order ? order[si] : si;
        int a = starts[s], b = starts[s + 1];
        for (int t = a; t < b; t++) {
            int nf = tag_feats(S, K, t, a, pred, R, use_right, b, f);
            score(&m, f, nf, sc);
            int best = -1; float bs = -INFINITY;
            const uint8_t *al = allowed ? allowed + (long)t * nclass : NULL;
            for (int k = 0; k < nclass; k++) if ((!al || al[k]) && sc[k] > bs) { bs = sc[k]; best = k; }
            if (best < 0) for (int k = 0; k < nclass; k++) if (sc[k] > bs) { bs = sc[k]; best = k; }
            if (gold && u) {
                (*c)++;
                if (best != gold[t]) { update(&m, f, nf, gold[t], 1.f); update(&m, f, nf, best, -1.f); }
                pred[t] = best;      // train on predicted history
                if (best == gold[t]) correct++;
            } else {
                pred[t] = best;
                if (gold && best == gold[t]) correct++;
            }
        }
    }
    free(sc);
    return correct;
}

// ---------------------------------------------------------------- parser (arc-hybrid)
// Words 1..n, ROOT = n+1 sits at the end of the buffer. Moves: 0 SHIFT, 1+2l LEFT-l,
// 2+2l RIGHT-l. LEFT attaches s0 to b0; RIGHT attaches s0 to s1. LEFT onto ROOT only
// when the stack holds one word (single root); the label is then forced to root_label.
#define MAXN 512
#define PF_MAX 136

typedef struct {
    int n;
    const u64 *W, *C;       // per word (index 0 unused, n+1 = root)
    const int *T;
    int stack[MAXN + 2], sp;
    int b;
    int head[MAXN + 2], lab[MAXN + 2];
    int l1[MAXN + 2], l2[MAXN + 2], r1[MAXN + 2], r2[MAXN + 2], nl[MAXN + 2], nr[MAXN + 2];
    u64 lset[MAXN + 2], rset[MAXN + 2];
    int tg[MAXN + 2];       // current tag of each word (joint model may change it at SHIFT)
    const int *cand;        // joint: 3 candidate tags per word (index*3+j), -1 = none
    const int *gtag;        // joint training: gold tags
} State;

static void st_init(State *s, int n, const u64 *W, const u64 *C, const int *T) {
    s->n = n; s->W = W; s->C = C; s->T = T; s->sp = 0; s->b = 1; s->cand = NULL; s->gtag = NULL;
    for (int i = 0; i <= n + 1; i++) s->tg[i] = T[i];
    for (int i = 0; i <= n + 1; i++) {
        s->head[i] = -1; s->lab[i] = -1; s->l1[i] = s->l2[i] = s->r1[i] = s->r2[i] = 0;
        s->nl[i] = s->nr[i] = 0; s->lset[i] = s->rset[i] = 0;
    }
}
static inline int S_(const State *s, int k) { return s->sp > k ? s->stack[s->sp - 1 - k] : 0; }
static inline int B_(const State *s, int k) { int i = s->b + k; return i <= s->n + 1 ? i : 0; }

static void add_arc(State *s, int h, int d, int l) {
    s->head[d] = h; s->lab[d] = l;
    if (d < h) { s->l2[h] = s->l1[h]; s->l1[h] = d; s->nl[h]++; s->lset[h] |= 1ULL << (l & 63); }
    else { s->r2[h] = s->r1[h]; s->r1[h] = d; s->nr[h]++; s->rset[h] |= 1ULL << (l & 63); }
}

static int valid_moves(const State *s, int *v) {   // v[0]=shift v[1]=left v[2]=right
    int root = s->n + 1;
    v[0] = s->b < root;                        // never shift ROOT
    v[1] = s->sp >= 1 && (s->b < root || s->sp == 1);
    v[2] = s->sp >= 2;
    return v[0] || v[1] || v[2];
}

static void apply_move(State *s, int mv, int root_label) {
    if (mv == 0) { s->stack[s->sp++] = s->b; s->b++; return; }
    int l = (mv - 1) >> 1;
    int s0 = s->stack[--s->sp];
    if (((mv - 1) & 1) == 0) { if (s->b == s->n + 1) l = root_label; add_arc(s, s->b, s0, l); }
    else add_arc(s, s->stack[s->sp - 1], s0, l);
}

static int FSET = 0;
void set_fset(int f) { FSET = f; }
#define V(p, x) ((p) ? (u64)(x) : 0x55ULL)
static int parse_feats(const State *s, u64 *f) {
    int s0 = S_(s, 0), s1 = S_(s, 1), s2 = S_(s, 2), n0 = B_(s, 0), n1 = B_(s, 1), n2 = B_(s, 2);
    int s0l1 = s0 ? s->l1[s0] : 0, s0l2 = s0 ? s->l2[s0] : 0, s0r1 = s0 ? s->r1[s0] : 0, s0r2 = s0 ? s->r2[s0] : 0;
    int n0l1 = n0 ? s->l1[n0] : 0, n0l2 = n0 ? s->l2[n0] : 0, s1r1 = s1 ? s->r1[s1] : 0, s1l1 = s1 ? s->l1[s1] : 0;
#define W_(p) V(p, s->W[p])
#define T_(p) V(p, s->tg[p] + 7)
#define C_(p) V(p, s->C[p])
#define L_(p) V(p, s->lab[p] + 3)
    u64 s0w = W_(s0), s0t = T_(s0), s0c = C_(s0), n0w = W_(n0), n0t = T_(n0), n0c = C_(n0);
    u64 s1w = W_(s1), s1t = T_(s1), s1c = C_(s1), n1w = W_(n1), n1t = T_(n1), n2w = W_(n2), n2t = T_(n2);
    u64 s2t = T_(s2), s2w = W_(s2);
    int d0 = (s0 && n0) ? n0 - s0 : 0; if (d0 > 5) d0 = d0 < 10 ? 6 : 7;
    int d1 = (s0 && s1) ? s0 - s1 : 0; if (d1 > 5) d1 = d1 < 10 ? 6 : 7;
    u64 vr0 = s0 ? s->nr[s0] : 9, vl0 = s0 ? s->nl[s0] : 9, vln = n0 ? s->nl[n0] : 9, vr1 = s1 ? s->nr[s1] : 9;
    u64 srl = s0 ? s->rset[s0] : 7, sll = s0 ? s->lset[s0] : 7, nll = n0 ? s->lset[n0] : 7, s1rl = s1 ? s->rset[s1] : 7;
    int k = 0;
#define F1(id, a) f[k++] = mix(id, a)
#define F2(id, a, b) f[k++] = mix(mix(id, a), b)
#define F3(id, a, b, c) f[k++] = mix(mix(mix(id, a), b), c)
#define F4(id, a, b, c, d) f[k++] = mix(mix(mix(mix(id, a), b), c), d)
    F1(1, 1);
    F1(2, s0w); F1(3, s0t); F2(4, s0w, s0t); F1(5, s0c);
    F1(6, n0w); F1(7, n0t); F2(8, n0w, n0t); F1(9, n0c);
    F1(10, n1w); F1(11, n1t); F2(12, n1w, n1t); F1(13, n2w); F1(14, n2t);
    F1(15, s1w); F1(16, s1t); F2(17, s1w, s1t); F1(18, s1c); F1(19, s2t); F1(20, s2w);
    F4(21, s0w, s0t, n0w, n0t); F3(22, s0w, s0t, n0w); F3(23, s0w, n0w, n0t); F3(24, s0w, s0t, n0t);
    F3(25, s0t, n0w, n0t); F2(26, s0w, n0w); F2(27, s0t, n0t); F2(28, n0t, n1t);
    F4(29, s1w, s1t, s0w, s0t); F2(30, s1w, s0w); F2(31, s1t, s0t); F3(32, s1t, s0w, s0t); F3(33, s1w, s1t, s0t);
    F3(34, n0t, n1t, n2t); F3(35, s0t, n0t, n1t); F3(36, s1t, s0t, n0t); F3(37, s2t, s1t, s0t);
    F3(38, s0t, T_(s0l1), n0t); F3(39, s0t, T_(s0r1), n0t); F3(40, s0t, n0t, T_(n0l1));
    F3(41, s1t, T_(s1r1), s0t); F3(42, s1t, s0t, T_(s0l1)); F3(43, s1t, s0t, T_(s0r1));
    F2(44, s0w, d0); F2(45, s0t, d0); F2(46, n0w, d0); F2(47, n0t, d0); F3(48, s0t, n0t, d0);
    F3(49, s1t, s0t, d1); F2(50, s1w, d1); F2(51, s0w, d1); F3(52, s1w, s0w, d1);
    F2(53, s0w, vr0); F2(54, s0t, vr0); F2(55, s0w, vl0); F2(56, s0t, vl0); F2(57, n0w, vln); F2(58, n0t, vln);
    F2(59, s1t, vr1); F2(60, s1w, vr1);
    F1(61, W_(s0l1)); F1(62, T_(s0l1)); F1(63, L_(s0l1)); F1(64, W_(s0r1)); F1(65, T_(s0r1)); F1(66, L_(s0r1));
    F1(67, W_(n0l1)); F1(68, T_(n0l1)); F1(69, L_(n0l1)); F1(70, T_(s1r1)); F1(71, L_(s1r1)); F1(72, T_(s1l1));
    F1(73, T_(s0l2)); F1(74, L_(s0l2)); F1(75, T_(s0r2)); F1(76, L_(s0r2)); F1(77, T_(n0l2)); F1(78, L_(n0l2));
    F3(79, s0t, T_(s0l1), T_(s0l2)); F3(80, s0t, T_(s0r1), T_(s0r2)); F3(81, n0t, T_(n0l1), T_(n0l2));
    F2(82, s0w, srl); F2(83, s0t, srl); F2(84, s0w, sll); F2(85, s0t, sll); F2(86, n0w, nll); F2(87, n0t, nll);
    F2(88, s1t, s1rl); F2(89, s1w, s1rl);
    F2(90, s0c, n0c); F2(91, s0c, n0t); F2(92, s0t, n0c); F2(93, s1c, s0c); F2(94, s1t, s0c); F2(95, s1c, s0t);
    F3(96, s0t, L_(s0l1), n0t); F3(97, s0t, L_(s0r1), n0t); F3(98, s1t, L_(s1r1), s0t);
    F3(99, s0w, n0t, n1t); F3(100, s0t, n0w, n1t); F4(101, s1t, s0t, n0t, n1t);
    F2(102, s0t, L_(s0l1)); F3(103, n0w, n0t, L_(n0l1)); F3(104, s1w, s0t, n0t);
    if (FSET >= 1) {   // preposition affinities for PP attachment
        F3(105, s1w, W_(s0l1), s0t); F2(106, s1w, W_(s0l1)); F3(107, s1t, W_(s0l1), s0w);
        F2(108, W_(s0l1), n0t); F3(109, W_(s0l1), s0w, n0w); F3(110, s2w, W_(s0l1), s1t);
    }
    if (FSET >= 2) {   // second-order: grandchildren and sibling label pairs
        int gl = s0l1 ? s->l1[s0l1] : 0, gr = s0r1 ? s->r1[s0r1] : 0, gn = n0l1 ? s->l1[n0l1] : 0, g1 = s1r1 ? s->r1[s1r1] : 0;
        F3(111, s0t, T_(s0l1), T_(gl)); F2(112, T_(gl), L_(gl)); F3(113, n0t, T_(n0l1), T_(gn));
        F3(114, s0t, T_(s0r1), T_(gr)); F2(115, s0w, L_(s0l1)); F2(116, s0w, L_(s0r1));
        F3(117, s1t, T_(s1r1), T_(g1)); F3(118, s0t, L_(s0l1), L_(s0l2)); F3(119, s0t, L_(s0r1), L_(s0r2));
        F3(120, n0t, L_(n0l1), L_(n0l2)); F3(121, n0w, L_(n0l1), L_(n0l2)); F3(122, s0t, L_(s0r1), n0t);
    }
    return k;
}

// cost of each move given gold heads/labels (projective), following Goldberg & Nivre 2013.
static void move_costs(const State *s, const int *gh, const int *gl, int nlab, int root_label, int *cost) {
    int v[3]; valid_moves(s, v);
    int n = s->n, root = n + 1, s0 = S_(s, 0), s1 = S_(s, 1), b = s->b;
    int nmoves = 1 + 2 * nlab;
    for (int m = 0; m < nmoves; m++) cost[m] = 1 << 20;
    if (v[0]) {   // SHIFT b: lose head of b in stack below s0, deps of b in stack
        int c = 0;
        for (int i = 0; i < s->sp; i++) {
            int k = s->stack[i];
            if (gh[b] == k && k != s0) c++;
            if (gh[k] == b) c++;
        }
        cost[0] = c;
    }
    if (s0) {
        // deps of s0 still in buffer (including b) are lost by either pop
        int dep = 0;
        for (int k = b; k <= n; k++) if (gh[k] == s0) dep++;
        if (v[1]) {   // LEFT: head b; lose head in s1 or buffer after b
            int c = dep;
            int h = gh[s0];
            if (h != b && (h == s1 || (h > b && h <= root))) c++;
            for (int l = 0; l < nlab; l++) {
                int cl = c;
                int ll = (b == root) ? root_label : l;
                if (h == b && gl[s0] != ll) cl++;
                if (b == root && l != root_label) cl += 1 << 10;   // only one root label move
                cost[1 + 2 * l] = cl;
            }
        }
        if (v[2]) {   // RIGHT: head s1; lose head in buffer
            int c = dep;
            int h = gh[s0];
            if (h >= b && h <= root) c++;
            for (int l = 0; l < nlab; l++) cost[2 + 2 * l] = c + ((h == s1 && gl[s0] != l) ? 1 : 0);
        }
    }
}

static inline unsigned rnd(unsigned *st) { *st = *st * 1103515245u + 12345u; return (*st >> 8) & 0xffffff; }

// One training (gold != NULL, u != NULL) or prediction pass over sentences.
// Sentence s occupies words offs[s]..offs[s+1]-1 of the flat arrays; arrays are laid out
// with index 0 unused and ROOT at n+1, so each sentence uses n+2 slots.
// out_head/out_lab receive predictions (same layout). Returns #correct heads (if gold).
long parser_pass(float *w, double *u, long long *c, u64 mask, int nlab, int root_label,
                 const u64 *W, const u64 *C, const int *T, const int *offs, const int *order, int nsent,
                 const int *gold_h, const int *gold_l, int *out_head, int *out_lab,
                 float explore_p, unsigned seed) {
    int nmoves = 1 + 2 * nlab;
    Model m = {w, u, mask, nmoves, c};
    State *s = malloc(sizeof(State));
    float *sc = malloc(sizeof(float) * nmoves);
    int *cost = malloc(sizeof(int) * nmoves);
    u64 f[PF_MAX];
    unsigned rs = seed ? seed : 1;
    long correct = 0;
    for (int si = 0; si < nsent; si++) {
        int sid = order ? order[si] : si;
        int o = offs[sid], n = offs[sid + 1] - o - 2;
        if (n < 1 || n > MAXN) continue;
        st_init(s, n, W + o, C + o, T + o);
        const int *gh = gold_h ? gold_h + o : NULL, *gl = gold_l ? gold_l + o : NULL;
        int v[3];
        while (valid_moves(s, v)) {
            int nf = parse_feats(s, f);
            score(&m, f, nf, sc);
            int best = -1; float bs = -INFINITY;
            for (int mv = 0; mv < nmoves; mv++) {
                int kind = mv == 0 ? 0 : ((mv - 1) & 1) + 1;
                if (!v[kind]) continue;
                if (kind == 1 && s->b == n + 1 && (mv - 1) / 2 != root_label) continue;
                if (sc[mv] > bs) { bs = sc[mv]; best = mv; }
            }
            if (best < 0) break;
            int next = best;
            if (gh && u) {
                move_costs(s, gh, gl, nlab, root_label, cost);
                int mc = 1 << 30;
                for (int mv = 0; mv < nmoves; mv++) if (cost[mv] < mc) mc = cost[mv];
                int gbest = -1; float gs = -INFINITY;
                for (int mv = 0; mv < nmoves; mv++) if (cost[mv] == mc && sc[mv] > gs) { gs = sc[mv]; gbest = mv; }
                (*c)++;
                if (cost[best] > mc) {
                    update(&m, f, nf, gbest, 1.f); update(&m, f, nf, best, -1.f);
                    next = ((float)rnd(&rs) / 16777216.f < explore_p) ? best : gbest;
                }
            }
            apply_move(s, next, root_label);
        }
        for (int i = 1; i <= n; i++) {
            int h = s->head[i];
            if (h == n + 1) h = 0;
            if (h < 0) { h = 0; s->lab[i] = root_label; }
            if (out_head) { out_head[o + i] = h; out_lab[o + i] = s->lab[i]; }
            if (gh) { int g = gh[i] == n + 1 ? 0 : gh[i]; if (g == h) correct++; }
        }
    }
    free(s); free(sc); free(cost);
    return correct;
}

// averaged weights: out = w - u / c
void average(const float *w, const double *u, long long c, long n, float *out) {
    for (long i = 0; i < n; i++) out[i] = (float)(w[i] - u[i] / (double)c);
}

// ---------------------------------------------------------------- beam search
// Structured perceptron with max-violation updates (Huang, Fayong & Guo 2012) over the
// same arc-hybrid system. The gold sequence is the static oracle: the zero-cost move
// with priority LEFT > RIGHT > SHIFT (correct label).
static void st_copy(State *d, const State *s) {
    int n = s->n, m = n + 2;
    d->n = n; d->W = s->W; d->C = s->C; d->T = s->T; d->sp = s->sp; d->b = s->b;
    memcpy(d->stack, s->stack, sizeof(int) * s->sp);
#define CP(a) memcpy(d->a, s->a, sizeof(s->a[0]) * m)
    CP(head); CP(lab); CP(l1); CP(l2); CP(r1); CP(r2); CP(nl); CP(nr); CP(lset); CP(rset); CP(tg);
    d->cand = s->cand; d->gtag = s->gtag;
#undef CP
}

static int oracle_move(const State *s, const int *gh, const int *gl, int nlab, int root_label, int *cost) {
    move_costs(s, gh, gl, nlab, root_label, cost);
    int nm = 1 + 2 * nlab, best = -1, bc = 1 << 30;
    // priority: LEFT, RIGHT, SHIFT among minimum-cost moves
    for (int pass = 0; pass < 3; pass++)
        for (int mv = 0; mv < nm; mv++) {
            int kind = mv == 0 ? 0 : ((mv - 1) & 1) + 1;
            int want = pass == 0 ? 1 : pass == 1 ? 2 : 0;
            if (kind != want) continue;
            if (cost[mv] < bc) { bc = cost[mv]; best = mv; }
        }
    return best;
}

typedef struct { float sc; int parent; int mv; int gold; } Cand;
static int cand_cmp(const void *a, const void *b) {
    float x = ((const Cand *)a)->sc, y = ((const Cand *)b)->sc;
    return x < y ? 1 : x > y ? -1 : 0;
}

static void replay_update(Model *m, const State *init, const int *moves, int upto, float d, int root_label, State *tmp) {
    u64 f[PF_MAX];
    st_copy(tmp, init);
    for (int t = 0; t < upto; t++) {
        int nf = parse_feats(tmp, f);
        update(m, f, nf, moves[t], d);
        apply_move(tmp, moves[t], root_label);
    }
}

long parser_beam_pass(float *w, double *u, long long *c, u64 mask, int nlab, int root_label,
                      const u64 *W, const u64 *C, const int *T, const int *offs, const int *order, int nsent,
                      const int *gold_h, const int *gold_l, int *out_head, int *out_lab, int B) {
    int nm = 1 + 2 * nlab;
    Model m = {w, u, mask, nm, c};
    State *beam = malloc(sizeof(State) * B), *nb = malloc(sizeof(State) * B), *tmp = malloc(sizeof(State)), *g = malloc(sizeof(State)), *init = malloc(sizeof(State));
    float *bsc = malloc(sizeof(float) * B), *nsc = malloc(sizeof(float) * B);
    int *isg = malloc(sizeof(int) * B), *nisg = malloc(sizeof(int) * B);
    float *sc = malloc(sizeof(float) * nm);
    int *cost = malloc(sizeof(int) * nm);
    Cand *cand = malloc(sizeof(Cand) * B * nm);
    int maxT = 2 * MAXN + 4;
    int *bp_par = malloc(sizeof(int) * maxT * B), *bp_mv = malloc(sizeof(int) * maxT * B);
    int *gmoves = malloc(sizeof(int) * maxT), *pmoves = malloc(sizeof(int) * maxT);
    float *gscore = malloc(sizeof(float) * (maxT + 1));
    u64 f[PF_MAX];
    long correct = 0;
    for (int si = 0; si < nsent; si++) {
        int sid = order ? order[si] : si;
        int o = offs[sid], n = offs[sid + 1] - o - 2;
        if (n < 1 || n > MAXN) continue;
        const int *gh = gold_h ? gold_h + o : NULL, *gl = gold_l ? gold_l + o : NULL;
        int training = gh && u;
        st_init(init, n, W + o, C + o, T + o);
        int Tn = 2 * n;
        if (training) {   // gold move sequence
            st_copy(g, init);
            for (int t = 0; t < Tn; t++) { gmoves[t] = oracle_move(g, gh, gl, nlab, root_label, cost); apply_move(g, gmoves[t], root_label); }
            st_copy(g, init);
            gscore[0] = 0;
        }
        int nbeam = 1; st_copy(&beam[0], init); bsc[0] = 0; isg[0] = 1;
        float maxv = 0; int maxt = -1, maxb = -1;
        int t;
        for (t = 0; t < Tn; t++) {
            int nc = 0;
            for (int b = 0; b < nbeam; b++) {
                int v[3]; if (!valid_moves(&beam[b], v)) continue;
                int nf = parse_feats(&beam[b], f);
                score(&m, f, nf, sc);
                for (int mv = 0; mv < nm; mv++) {
                    int kind = mv == 0 ? 0 : ((mv - 1) & 1) + 1;
                    if (!v[kind]) continue;
                    if (kind == 1 && beam[b].b == n + 1 && (mv - 1) / 2 != root_label) continue;
                    cand[nc].sc = bsc[b] + sc[mv]; cand[nc].parent = b; cand[nc].mv = mv;
                    cand[nc].gold = training && isg[b] && mv == gmoves[t]; nc++;
                }
            }
            if (nc == 0) break;
            qsort(cand, nc, sizeof(Cand), cand_cmp);
            int k = nc < B ? nc : B;
            int gold_in = 0;
            for (int i = 0; i < k; i++) {
                st_copy(&nb[i], &beam[cand[i].parent]); apply_move(&nb[i], cand[i].mv, root_label);
                nsc[i] = cand[i].sc; nisg[i] = cand[i].gold; gold_in |= cand[i].gold;
                bp_par[t * B + i] = cand[i].parent; bp_mv[t * B + i] = cand[i].mv;
            }
            State *tsw = beam; beam = nb; nb = tsw;
            float *fsw = bsc; bsc = nsc; nsc = fsw;
            int *isw = isg; isg = nisg; nisg = isw;
            nbeam = k;
            if (training) {
                int nf = parse_feats(g, f); score(&m, f, nf, sc);
                gscore[t + 1] = gscore[t] + sc[gmoves[t]];
                apply_move(g, gmoves[t], root_label);
                float viol = bsc[0] - gscore[t + 1];
                if (!isg[0] && viol >= maxv) { maxv = viol; maxt = t; maxb = 0; }
                if (!gold_in && maxt < 0) { maxv = viol; maxt = t; maxb = 0; }
            }
        }
        if (training) {
            (*c)++;
            if (maxt >= 0) {
                // reconstruct the best beam item's moves up to maxt: need back-pointers from that step
                int b = maxb;
                for (int tt = maxt; tt >= 0; tt--) { pmoves[tt] = bp_mv[tt * B + b]; b = bp_par[tt * B + b]; }
                replay_update(&m, init, gmoves, maxt + 1, 1.f, root_label, tmp);
                replay_update(&m, init, pmoves, maxt + 1, -1.f, root_label, tmp);
            }
        }
        // output: best final item
        State *best = &beam[0];
        for (int i = 1; i <= n; i++) {
            int h = best->head[i];
            if (h == n + 1) h = 0;
            if (h < 0) { h = 0; best->lab[i] = root_label; }
            if (out_head) { out_head[o + i] = h; out_lab[o + i] = best->lab[i]; }
            if (gh) { int gg = gh[i] == n + 1 ? 0 : gh[i]; if (gg == h) correct++; }
        }
    }
    free(beam); free(nb); free(tmp); free(g); free(init); free(bsc); free(nsc); free(isg); free(nisg);
    free(sc); free(cost); free(cand); free(bp_par); free(bp_mv); free(gmoves); free(pmoves); free(gscore);
    return correct;
}

// load helper (no numpy needed): out[idx[i]] = half_to_float(val[i])
static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (m == 0) f = s << 31; else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); } }
    else if (e == 31) f = (s << 31) | (255 << 23) | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}
void scatter_f16(const uint32_t *idx, const uint16_t *val, long n, float *out) {
    for (long i = 0; i < n; i++) out[idx[i]] = h2f(val[i]);
}


// ---------------------------------------------------------------- joint tagging + parsing (beam)
// SHIFT comes in 3 variants: shift the word with its 1st, 2nd or 3rd tagger candidate tag.
// Moves: 0..2 SHIFT_j, 3+2l LEFT-l, 4+2l RIGHT-l. Weights use the legacy classes (0 = shift,
// 1+2l, 2+2l); a SHIFT_j adds candidate features scored on class 0.
#define NSH 3
static float *MARG = NULL;
void set_margin_out(float *p) { MARG = p; }
static int *ALT_H = NULL, *ALT_L = NULL;
void set_alt_out(int *h, int *l) { ALT_H = h; ALT_L = l; }
static int cand_feats(const State *s, int j, u64 *f) {
    int b = s->b;
    int c = s->cand[b * 3 + j];
    int s0 = S_(s, 0), s1 = S_(s, 1), n1 = B_(s, 1);
    u64 ct = (u64)c + 1000, s0t = T_(s0), s1t = T_(s1), n1t = T_(n1), bw = s->W[b], s0w = W_(s0);
    int k = 0;
    F1(201, ct); F2(202, ct, j); F2(203, ct, s0t); F3(204, ct, s0t, s1t); F2(205, ct, bw); F2(206, ct, n1t);
    F2(207, ct, s0w); F3(208, ct, bw, s0t); F2(209, ct, s->C[b]); F3(210, ct, s0t, n1t); F3(211, ct, j, bw);
    return k;
}

static void apply_joint(State *s, int mv, int root_label) {
    if (mv < NSH) {
        if (s->cand && s->cand[s->b * 3 + mv] >= 0) s->tg[s->b] = s->cand[s->b * 3 + mv];
        s->stack[s->sp++] = s->b; s->b++; return;
    }
    apply_move(s, mv - NSH + 1, root_label);
}

static void replay_joint(Model *m, const State *init, const int *moves, int upto, float d, int root_label, State *tmp) {
    u64 f[PF_MAX], g[32];
    st_copy(tmp, init);
    for (int t = 0; t < upto; t++) {
        int nf = parse_feats(tmp, f);
        int mv = moves[t];
        update(m, f, nf, mv < NSH ? 0 : mv - NSH + 1, d);
        if (mv < NSH && tmp->cand) { int ng = cand_feats(tmp, mv, g); update(m, g, ng, 0, d); }
        apply_joint(tmp, mv, root_label);
    }
}

long parser_joint_pass(float *w, double *u, long long *c, u64 mask, int nlab, int root_label,
                       const u64 *W, const u64 *C, const int *T, const int *CAND, const int *GT, const int *offs,
                       const int *order, int nsent, const int *gold_h, const int *gold_l,
                       int *out_head, int *out_lab, int *out_tag, int B) {
    int nm = 1 + 2 * nlab, njm = NSH + 2 * nlab;
    Model m = {w, u, mask, nm, c};
    State *beam = malloc(sizeof(State) * B), *nb = malloc(sizeof(State) * B), *tmp = malloc(sizeof(State)), *g = malloc(sizeof(State)), *init = malloc(sizeof(State));
    float *bsc = malloc(sizeof(float) * B), *nsc = malloc(sizeof(float) * B);
    int *isg = malloc(sizeof(int) * B), *nisg = malloc(sizeof(int) * B);
    float *sc = malloc(sizeof(float) * nm);
    float one[1];
    int *cost = malloc(sizeof(int) * nm);
    Cand *cand = malloc(sizeof(Cand) * B * njm);
    int maxT = 2 * MAXN + 4;
    int *bp_par = malloc(sizeof(int) * maxT * B), *bp_mv = malloc(sizeof(int) * maxT * B);
    int *gmoves = malloc(sizeof(int) * maxT), *pmoves = malloc(sizeof(int) * maxT);
    float *gscore = malloc(sizeof(float) * (maxT + 1));
    u64 f[PF_MAX], cf[32];
    long correct = 0;
    Model m1 = {w, u, mask, 1, c};
    for (int si = 0; si < nsent; si++) {
        int sid = order ? order[si] : si;
        int o = offs[sid], n = offs[sid + 1] - o - 2;
        if (n < 1 || n > MAXN) continue;
        const int *gh = gold_h ? gold_h + o : NULL, *gl = gold_l ? gold_l + o : NULL;
        int training = gh && u;
        st_init(init, n, W + o, C + o, T + o);
        init->cand = CAND ? CAND + (long)o * 3 : NULL;
        init->gtag = GT ? GT + o : NULL;
        int Tn = 2 * n;
        if (training) {
            st_copy(g, init);
            for (int t = 0; t < Tn; t++) {
                int mv = oracle_move(g, gh, gl, nlab, root_label, cost);
                if (mv == 0) {
                    int j = 0;
                    if (g->cand && g->gtag) for (int jj = 0; jj < NSH; jj++) if (g->cand[g->b * 3 + jj] == g->gtag[g->b]) { j = jj; break; }
                    mv = j;
                } else mv = mv - 1 + NSH;
                gmoves[t] = mv; apply_joint(g, mv, root_label);
            }
            st_copy(g, init); gscore[0] = 0;
        }
        int nbeam = 1; st_copy(&beam[0], init); bsc[0] = 0; isg[0] = 1;
        float maxv = 0; int maxt = -1, maxb = -1;
        for (int t = 0; t < Tn; t++) {
            int ncand = 0;
            for (int b = 0; b < nbeam; b++) {
                int v[3]; if (!valid_moves(&beam[b], v)) continue;
                int nf = parse_feats(&beam[b], f);
                score(&m, f, nf, sc);
                if (v[0]) {
                    for (int j = 0; j < NSH; j++) {
                        float ex = 0;
                        if (beam[b].cand) {
                            int cj = beam[b].cand[beam[b].b * 3 + j];
                            if (cj < 0 || (j > 0 && cj == beam[b].cand[beam[b].b * 3])) continue;
                            int ng = cand_feats(&beam[b], j, cf); score(&m1, cf, ng, one); ex = one[0];
                        } else if (j > 0) continue;
                        cand[ncand].sc = bsc[b] + sc[0] + ex; cand[ncand].parent = b; cand[ncand].mv = j;
                        cand[ncand].gold = training && isg[b] && j == gmoves[t]; ncand++;
                    }
                }
                for (int mv = 1; mv < nm; mv++) {
                    int kind = ((mv - 1) & 1) + 1;
                    if (!v[kind]) continue;
                    if (kind == 1 && beam[b].b == n + 1 && (mv - 1) / 2 != root_label) continue;
                    int jm = mv - 1 + NSH;
                    cand[ncand].sc = bsc[b] + sc[mv]; cand[ncand].parent = b; cand[ncand].mv = jm;
                    cand[ncand].gold = training && isg[b] && jm == gmoves[t]; ncand++;
                }
            }
            if (ncand == 0) break;
            qsort(cand, ncand, sizeof(Cand), cand_cmp);
            int k = ncand < B ? ncand : B;
            int gold_in = 0;
            for (int i = 0; i < k; i++) {
                st_copy(&nb[i], &beam[cand[i].parent]); apply_joint(&nb[i], cand[i].mv, root_label);
                nsc[i] = cand[i].sc; nisg[i] = cand[i].gold; gold_in |= cand[i].gold;
                bp_par[t * B + i] = cand[i].parent; bp_mv[t * B + i] = cand[i].mv;
            }
            State *tsw = beam; beam = nb; nb = tsw;
            float *fsw = bsc; bsc = nsc; nsc = fsw;
            int *isw = isg; isg = nisg; nisg = isw;
            nbeam = k;
            if (training) {
                int nf = parse_feats(g, f); score(&m, f, nf, sc);
                int gm = gmoves[t];
                float gs = gm < NSH ? sc[0] : sc[gm - NSH + 1];
                if (gm < NSH && g->cand) { int ng = cand_feats(g, gm, cf); score(&m1, cf, ng, one); gs += one[0]; }
                gscore[t + 1] = gscore[t] + gs;
                apply_joint(g, gm, root_label);
                float viol = bsc[0] - gscore[t + 1];
                if (!isg[0] && viol >= maxv) { maxv = viol; maxt = t; maxb = 0; }
                (void)gold_in;
            }
        }
        if (training) {
            (*c)++;
            if (maxt >= 0) {
                int b = maxb;
                for (int tt = maxt; tt >= 0; tt--) { pmoves[tt] = bp_mv[tt * B + b]; b = bp_par[tt * B + b]; }
                replay_joint(&m, init, gmoves, maxt + 1, 1.f, root_label, tmp);
                replay_joint(&m, init, pmoves, maxt + 1, -1.f, root_label, tmp);
            }
        }
        State *best = &beam[0];
        if (MARG) MARG[sid] = nbeam > 1 ? bsc[0] - bsc[1] : 1000.f;
        if (ALT_H) {   // the runner-up analysis, for stability checks downstream
            State *alt = nbeam > 1 ? &beam[1] : &beam[0];
            for (int i = 1; i <= n; i++) {
                int h = alt->head[i];
                if (h == n + 1) h = 0;
                if (h < 0) { h = 0; alt->lab[i] = root_label; }
                ALT_H[o + i] = h; ALT_L[o + i] = alt->lab[i];
            }
        }
        for (int i = 1; i <= n; i++) {
            int h = best->head[i];
            if (h == n + 1) h = 0;
            if (h < 0) { h = 0; best->lab[i] = root_label; }
            if (out_head) { out_head[o + i] = h; out_lab[o + i] = best->lab[i]; }
            if (out_tag) out_tag[o + i] = best->tg[i];
            if (gh) { int gg = gh[i] == n + 1 ? 0 : gh[i]; if (gg == h) correct++; }
        }
    }
    free(beam); free(nb); free(tmp); free(g); free(init); free(bsc); free(nsc); free(isg); free(nisg);
    free(sc); free(cost); free(cand); free(bp_par); free(bp_mv); free(gmoves); free(pmoves); free(gscore);
    return correct;
}

// top-3 classes per token from the tagger (prediction pass with the same features)
long tagger_top3(const float *w, u64 mask, int nclass, const u64 *S, int K, const int *starts, int nsent,
                 const int *R, int use_right, int *top3, float margin) {
    Model m = {(float *)w, NULL, mask, nclass, NULL};
    u64 f[TAG_MAXF + 16];
    float *sc = malloc(sizeof(float) * nclass);
    int *pred = malloc(sizeof(int) * (starts[nsent] + 1));
    for (int s = 0; s < nsent; s++) {
        int a = starts[s], b = starts[s + 1];
        for (int t = a; t < b; t++) {
            int nf = tag_feats(S, K, t, a, pred, R, use_right, b, f);
            score(&m, f, nf, sc);
            int b1 = -1, b2 = -1, b3 = -1;
            for (int k = 0; k < nclass; k++) {
                if (b1 < 0 || sc[k] > sc[b1]) { b3 = b2; b2 = b1; b1 = k; }
                else if (b2 < 0 || sc[k] > sc[b2]) { b3 = b2; b2 = k; }
                else if (b3 < 0 || sc[k] > sc[b3]) b3 = k;
            }
            pred[t] = b1;
            // keep 2nd/3rd only when reasonably close
            top3[t * 3] = b1;
            top3[t * 3 + 1] = (b2 >= 0 && sc[b1] - sc[b2] < margin) ? b2 : -1;
            top3[t * 3 + 2] = (b3 >= 0 && sc[b1] - sc[b3] < margin) ? b3 : -1;
        }
    }
    free(sc); free(pred);
    return 0;
}
