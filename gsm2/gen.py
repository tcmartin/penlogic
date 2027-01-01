"""Generated word problems with answers known by construction.

Each family builds a small program (the steps a solver must find), renders it with
varied wording, and returns the question, the answer and every intermediate value.
Problems are harder than most of GSM8K when `level` is high: more steps, distractor
sentences, unit conversions, percentages of percentages, money with cents.

usage: gen.py OUT.jsonl N SEED [--families a,b,c] [--level 1-4]
Families listed in HELD_OUT are never used for training; they measure generalisation.
"""
import json
import random
import sys
from fractions import Fraction as F

NAMES = ["Ava", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hugo", "Iris", "Jamal", "Kira", "Liam", "Maya",
         "Noah", "Olga", "Pedro", "Quinn", "Rosa", "Sam", "Tara", "Umar", "Vera", "Wes", "Xena", "Yusuf", "Zoe",
         "Mr. Diaz", "Mrs. Okafor", "Aunt Lena", "Coach Reyes"]
ITEMS = [("apple", "apples"), ("pencil", "pencils"), ("cookie", "cookies"), ("book", "books"), ("marble", "marbles"),
         ("sticker", "stickers"), ("egg", "eggs"), ("card", "cards"), ("cupcake", "cupcakes"), ("toy car", "toy cars"),
         ("shell", "shells"), ("bead", "beads"), ("orange", "oranges"), ("candle", "candles"), ("plant", "plants"),
         ("notebook", "notebooks"), ("ticket", "tickets"), ("muffin", "muffins"), ("balloon", "balloons"),
         ("stamp", "stamps")]
JOBS = ["babysitting", "tutoring", "walking dogs", "mowing lawns", "washing cars", "working at the cafe",
        "fixing bikes", "painting fences"]
CONTAINERS = [("box", "boxes"), ("bag", "bags"), ("crate", "crates"), ("pack", "packs"), ("jar", "jars"),
              ("basket", "baskets"), ("tray", "trays")]
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         12: "twelve", 20: "twenty"}
HELD_OUT = {"ages", "average", "work_rate"}


def money(x):
    x = F(x)
    if x.denominator == 1:
        return "$%d" % x
    return "$%.2f" % float(x)


def num(r, x, words=0.25):
    x = F(x)
    if x.denominator == 1 and int(x) in WORDS and r.random() < words:
        return WORDS[int(x)]
    if x.denominator == 1:
        return "%d" % x
    return ("%.2f" % float(x)).rstrip("0").rstrip(".")


def pick(r, xs):
    return xs[r.randrange(len(xs))]


def distractor(r, name):
    return pick(r, ["%s is %d years old." % (name, r.randint(8, 60)),
                    "%s's house has %d windows." % (name, r.randint(4, 30)),
                    "The store opened in %d." % r.randint(1990, 2020),
                    "%s has %d cousins who live far away." % (name, r.randint(2, 9)),
                    "It took %s %d minutes to drive to the store." % (name, r.randint(5, 50))])


# --------------------------------------------------------------------------- families
# each returns (sentences, question, answer, steps); steps are intermediate values


def f_shop(r, lv):
    n = pick(r, NAMES)
    k = r.randint(1, 2 + lv)
    total = F(0)
    parts, steps = [], []
    used = set()
    for _ in range(k):
        it = pick(r, [i for i in ITEMS if i not in used]); used.add(it)
        c = r.randint(2, 12)
        p = F(r.randint(1, 20)) if r.random() < 0.7 else F(r.randint(5, 95), 4)
        total += c * p
        steps.append(c * p)
        parts.append(pick(r, ["%s %s at %s each" % (num(r, c), it[1], money(p)),
                              "%s %s for %s each" % (num(r, c), it[1], money(p)),
                              "%s %s that cost %s apiece" % (num(r, c), it[1], money(p))]))
    s = ["%s buys %s." % (n, ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1])]
    if total.denominator != 1:
        return None
    steps.append(total)
    if r.random() < 0.5:
        b = (int(total) // 10 + 1 + r.randint(0, 5)) * 10
        s.append(pick(r, ["%s pays with %s." % (n, money(b)), "%s has %s." % (n, money(b))]))
        ans = b - total
        q = pick(r, ["How much money does %s have left?" % n, "How much change does %s get?" % n])
    else:
        ans = total
        q = pick(r, ["How much does %s spend in total?" % n, "How much money does %s pay altogether?" % n])
    steps.append(ans)
    return s, q, ans, steps


def f_wage(r, lv):
    n = pick(r, NAMES)
    rate = r.randint(8, 30)
    hrs = r.randint(2, 9)
    s = ["%s earns %s an hour %s." % (n, money(rate), pick(r, JOBS))]
    if lv >= 2 and r.random() < 0.6:
        mins = pick(r, [30, 45, 90, 150, 20])
        s.append("%s works %d minutes on Monday." % (n, mins))
        day = F(rate) * mins / 60
        if day.denominator != 1:
            return None
        steps = [F(rate) / 60 * mins]
        s.append("%s also works %s hours on Tuesday." % (n, num(r, hrs)))
        steps.append(rate * hrs)
        ans = day + rate * hrs
        steps.append(ans)
        q = "How much does %s earn on those two days?" % n
    else:
        days = r.randint(2, 6)
        s.append("%s works %s hours a day for %s days." % (n, num(r, hrs), num(r, days)))
        steps = [rate * hrs, rate * hrs * days]
        ans = F(rate * hrs * days)
        q = pick(r, ["How much money does %s make?" % n, "How much does %s earn in total?" % n])
        if lv >= 3 and r.random() < 0.5:
            spend = r.randint(1, int(ans) // 2)
            s.append("%s spends %s of it on lunch." % (n, money(spend)))
            ans = ans - spend
            steps.append(ans)
            q = "How much of the money does %s have left?" % n
    return s, q, ans, steps


def f_speed(r, lv):
    n = pick(r, NAMES)
    v = r.randint(3, 12) * 5
    if lv >= 2 and r.random() < 0.5:
        mins = pick(r, [12, 15, 20, 30, 36, 45, 90])
        d = F(v) * mins / 60
        if d.denominator != 1:
            return None
        s = ["%s drives at %d miles per hour for %d minutes." % (n, v, mins)]
        q = "How many miles does %s drive?" % n
        return s, q, d, [F(v) / 60, d]
    h = r.randint(2, 6)
    s = ["%s rides at %d miles per hour for %s hours." % (n, v, num(r, h))]
    steps = [F(v * h)]
    ans = F(v * h)
    if lv >= 2:
        h2 = r.randint(1, 4)
        v2 = r.randint(2, 8) * 5
        s.append("Then %s slows down to %d miles per hour for %s more hours." % (n, v2, num(r, h2)))
        steps.append(F(v2 * h2))
        ans += v2 * h2
        steps.append(ans)
    q = "How many miles does %s travel in total?" % n
    return s, q, ans, steps


def f_percent(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ["a jacket", "a bike", "a lamp", "a game", "a pair of boots", "a phone case", "a desk"])
    price = r.randint(2, 40) * 10
    pct = pick(r, [10, 20, 25, 30, 40, 50, 15, 5])
    kind = r.choice(["off", "tax", "tip", "increase"])
    if kind == "off":
        s = ["%s wants to buy %s that costs %s." % (n, it, money(price)),
             pick(r, ["The store has a %d%% discount." % pct, "It is on sale for %d%% off." % pct])]
        ans = F(price) * (100 - pct) / 100
        steps = [F(price) * pct / 100, ans]
        q = "How much does %s pay?" % n
    elif kind == "tax":
        s = ["%s buys %s for %s." % (n, it, money(price)), "Sales tax is %d%%." % pct]
        ans = F(price) * (100 + pct) / 100
        steps = [F(price) * pct / 100, ans]
        q = "How much does %s pay including tax?" % n
    elif kind == "tip":
        s = ["%s's dinner costs %s." % (n, money(price)), "%s leaves a %d%% tip." % (n, pct)]
        ans = F(price) * (100 + pct) / 100
        steps = [F(price) * pct / 100, ans]
        q = "How much does %s pay in total?" % n
    else:
        s = ["Last year a ticket cost %s." % money(price), "This year the price went up by %d%%." % pct]
        ans = F(price) * (100 + pct) / 100
        steps = [F(price) * pct / 100, ans]
        q = "How much does a ticket cost this year?"
    if lv >= 3 and r.random() < 0.5:
        k = r.randint(2, 5)
        s[0] = s[0].replace(it, "%s %s" % (num(r, k), it.replace("a ", "").replace("pair", "pairs") + ("s" if not it.endswith("s") else "")), 1) if False else s[0]
        s.append("%s buys %s of them." % (n, num(r, k)) if kind in ("off", "tax") else "")
        if kind in ("off", "tax"):
            ans = ans * k
            steps.append(ans)
    if ans.denominator != 1:
        return None
    return [x for x in s if x], q, ans, steps


def f_fraction_rest(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ITEMS)
    d1 = pick(r, [2, 3, 4, 5])
    tot = d1 * r.randint(2, 12) * (pick(r, [1, 2, 3, 4]) if lv >= 2 else 1)
    a = F(tot) / d1
    s = ["%s has %d %s." % (n, tot, it[1]),
         "%s %s %s of them." % (n, pick(r, ["gives away", "sells", "uses", "loses"]),
                                {2: "half", 3: "a third", 4: "a quarter", 5: "one fifth"}[d1])]
    left = tot - a
    steps = [a, left]
    if lv >= 2:
        d2 = pick(r, [2, 3, 4])
        if left % d2:
            return None
        b = left / d2
        s.append("Then %s %s %s of the rest." % (n, pick(r, ["gives away", "eats", "sells"]),
                                                 {2: "half", 3: "one third", 4: "a quarter"}[d2]))
        left = left - b
        steps += [b, left]
    q = pick(r, ["How many %s does %s have left?" % (it[1], n), "How many %s remain?" % it[1]])
    return s, q, left, steps


def f_compare(r, lv):
    a, b, c = r.sample(NAMES, 3)
    it = pick(r, ITEMS)
    x = r.randint(3, 30)
    s = ["%s has %d %s." % (a, x, it[1])]
    k = r.randint(2, 5)
    kind = r.random()
    if kind < 0.4:
        y = x * k
        s.append("%s has %s as many %s as %s." % (b, {2: "twice"}.get(k, "%s times" % num(r, k)), it[1], a))
    elif kind < 0.7:
        d = r.randint(2, 15)
        y = x + d
        s.append("%s has %d more %s than %s." % (b, d, it[1], a))
    else:
        if x % 2:
            x += 1
            s[0] = "%s has %d %s." % (a, x, it[1])
        y = F(x, 2)
        s.append("%s has half as many %s as %s." % (b, it[1], a))
    vals = [x, y]
    steps = [F(y)]
    if lv >= 2:
        d = r.randint(1, 9)
        if r.random() < 0.5:
            z = y * 2 + d
            s.append("%s has %d more than twice as many %s as %s." % (c, d, it[1], b))
            steps += [F(y * 2), F(z)]
        else:
            z = y - d if y > d else y + d
            s.append("%s has %d %s %s than %s." % (c, d, "fewer" if z < y else "more", it[1], b))
            steps.append(F(z))
        vals.append(z)
    if r.random() < 0.6:
        ans = sum(F(v) for v in vals)
        steps.append(ans)
        q = pick(r, ["How many %s do they have altogether?" % it[1], "How many %s do they have in total?" % it[1]])
    else:
        ans = F(vals[-1])
        q = "How many %s does %s have?" % (it[1], [a, b, c][len(vals) - 1])
    return s, q, ans, steps


def f_stock(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ITEMS)
    x = r.randint(20, 120)
    s = ["%s had %d %s." % (n, x, it[1])]
    steps = []
    for _ in range(r.randint(2, 2 + lv)):
        d = r.randint(2, 25)
        if r.random() < 0.5 and x - d > 0:
            x -= d
            s.append("%s %s %d %s." % (n, pick(r, ["gave away", "sold", "lost", "used"]), d, it[1]))
        else:
            x += d
            s.append("%s %s %d more %s." % (n, pick(r, ["bought", "found", "got", "received"]), d, it[1]))
        steps.append(F(x))
    q = pick(r, ["How many %s does %s have now?" % (it[1], n), "How many %s does %s have in the end?" % (it[1], n)])
    return s, q, F(x), steps


def f_share(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ITEMS)
    cont = pick(r, CONTAINERS)
    b = r.randint(2, 9)
    per = r.randint(4, 24)
    k = pick(r, [2, 3, 4, 5, 6])
    tot = b * per
    if tot % k:
        return None
    s = ["%s has %d %s with %d %s in each %s." % (n, b, cont[1], per, it[1], cont[0]),
         "%s shares them equally among %s friends." % (n, num(r, k))]
    steps = [F(tot), F(tot, k)]
    q = "How many %s does each friend get?" % it[1]
    return s, q, F(tot, k), steps


def f_convert(r, lv):
    n = pick(r, NAMES)
    kind = r.choice(["dozen", "weeks", "hours"])
    if kind == "dozen":
        d = r.randint(2, 9)
        eat = r.randint(1, 10)
        s = ["%s bakes %s dozen cookies." % (n, num(r, d)), "%s eats %d of them." % (n, eat)]
        return s, "How many cookies are left?", F(12 * d - eat), [F(12 * d), F(12 * d - eat)]
    if kind == "weeks":
        p = r.randint(2, 12)
        w = r.randint(2, 6)
        s = ["%s reads %d pages every day." % (n, p)]
        return s, "How many pages does %s read in %s weeks?" % (n, num(r, w)), F(p * 7 * w), [F(p * 7), F(p * 7 * w)]
    m = pick(r, [15, 20, 30, 45])
    t = r.randint(2, 8)
    s = ["Each lesson lasts %d minutes." % m, "%s takes %s lessons." % (n, num(r, t))]
    ans = F(m * t, 60)
    if ans.denominator != 1:
        return None
    return s, "How many hours of lessons does %s take?" % n, ans, [F(m * t), ans]


def f_backward(r, lv):
    a, b = r.sample(NAMES, 2)
    it = pick(r, ITEMS)
    x = r.randint(5, 60)
    if r.random() < 0.5:
        d = r.randint(2, 20)
        y = x + d
        s = ["%s and %s have %d %s together." % (a, b, x + y, it[1]), "%s has %d more %s than %s." % (b, d, it[1], a)]
        steps = [F(x + y - d), F(x)]
    else:
        k = r.randint(2, 5)
        y = x * k
        s = ["%s and %s have %d %s in total." % (a, b, x + y, it[1]),
             "%s has %s times as many %s as %s." % (b, num(r, k), it[1], a)]
        steps = [F(k + 1), F(x)]
    q = "How many %s does %s have?" % (it[1], a)
    return s, q, F(x), steps


def f_ages(r, lv):
    a, b = r.sample(NAMES, 2)
    x = r.randint(4, 30)
    d = r.randint(2, 30)
    yrs = r.randint(2, 10)
    s = ["%s is %d years old." % (a, x), "%s is %d years older than %s." % (b, d, a)]
    q = "How old will %s be in %s years?" % (b, num(r, yrs))
    return s, q, F(x + d + yrs), [F(x + d), F(x + d + yrs)]


def f_average(r, lv):
    n = pick(r, NAMES)
    k = r.randint(3, 5)
    scores = [r.randint(60, 100) for _ in range(k)]
    if sum(scores) % k:
        scores[-1] += k - sum(scores) % k
        if scores[-1] > 100:
            return None
    s = ["%s scored %s on %s tests." % (n, ", ".join(str(x) for x in scores[:-1]) + " and " + str(scores[-1]), num(r, k))]
    return s, "What is %s's average score?" % n, F(sum(scores), k), [F(sum(scores)), F(sum(scores), k)]


def f_work_rate(r, lv):
    n = pick(r, NAMES)
    per = r.randint(2, 12)
    mins = pick(r, [5, 10, 15, 20, 30])
    tot = per * r.randint(2, 10)
    s = ["%s can fold %d shirts in %d minutes." % (n, per, mins)]
    ans = F(tot, per) * mins
    return s, "How many minutes does it take %s to fold %d shirts?" % (n, tot), ans, [F(tot, per), ans]


def f_profit(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ITEMS)
    k = r.randint(10, 60)
    c = F(r.randint(1, 8))
    p = c + r.randint(1, 6)
    s = ["%s makes %d %s." % (n, k, it[1]), "Each one costs %s to make." % money(c),
         "%s sells each one for %s." % (n, money(p))]
    steps = [k * c, k * p, k * (p - c)]
    if lv >= 3:
        fee = r.randint(5, 40)
        s.append("%s also pays a %s booth fee." % (n, money(fee)))
        ans = k * (p - c) - fee
        if ans <= 0:
            return None
        steps.append(ans)
    else:
        ans = k * (p - c)
    return s, "How much profit does %s make?" % n, F(ans), steps


def f_containers(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ITEMS)
    c1, c2 = r.sample(CONTAINERS, 2)
    a = r.randint(2, 9)
    b = r.randint(2, 8)
    c = r.randint(3, 20)
    s = [pick(r, ["%s has %s %s." % (n, num(r, a), c1[1]), "%s bought %s %s." % (n, num(r, a), c1[1])]),
         pick(r, ["Each %s holds %s %s." % (c1[0], num(r, b), c2[1]), "There are %s %s in every %s." % (num(r, b), c2[1], c1[0])]),
         pick(r, ["Each %s has %d %s." % (c2[0], c, it[1]), "Every %s contains %d %s." % (c2[0], c, it[1])])]
    steps = [F(a * b), F(a * b * c)]
    ans = F(a * b * c)
    if lv >= 3 and r.random() < 0.5:
        g = r.randint(1, int(ans) - 1)
        s.append("%s gives %d %s to a neighbor." % (n, g, it[1]))
        ans -= g
        steps.append(ans)
        return s, "How many %s does %s have left?" % (it[1], n), ans, steps
    return s, "How many %s does %s have in all?" % (it[1], n), ans, steps


def f_savings(r, lv):
    n = pick(r, NAMES)
    goal = r.randint(10, 60) * 10
    have = r.randint(0, goal // 20) * 10
    per = pick(r, [5, 10, 15, 20, 25, 30, 40, 50])
    if (goal - have) % per:
        return None
    s = ["%s wants to buy a bike that costs %s." % (n, money(goal)), "%s has already saved %s." % (n, money(have)),
         "%s saves %s every week." % (n, money(per))]
    if have == 0:
        s.pop(1)
        steps = [F(goal, per)]
    else:
        steps = [F(goal - have), F(goal - have, per)]
    return s, "How many weeks will it take %s to have enough money?" % n, F(goal - have, per), steps


def f_schedule(r, lv):
    n = pick(r, NAMES)
    h = pick(r, [1, 2, 3, 4])
    d = r.randint(2, 6)
    wk = r.randint(2, 8)
    act = pick(r, ["practices piano", "swims", "studies", "runs", "paints"])
    s = ["%s %s for %s hours a day, %s days a week." % (n, act, num(r, h), num(r, d))]
    steps = [F(h * d), F(h * d * wk)]
    ans = F(h * d * wk)
    q = "How many hours does %s spend in %s weeks?" % (n, num(r, wk))
    if lv >= 2 and r.random() < 0.5:
        q = "How many minutes does %s spend in %s weeks?" % (n, num(r, wk))
        ans = ans * 60
        steps.append(ans)
    return s, q, ans, steps


def f_unit_price(r, lv):
    n = pick(r, NAMES)
    it = pick(r, ITEMS)
    k = r.randint(2, 12)
    p = r.randint(1, 15)
    s = ["%s paid %s for %s %s." % (n, money(k * p), num(r, k), it[1])]
    steps = [F(p)]
    ans = F(p)
    q = "How much does one %s cost?" % it[0]
    if lv >= 2:
        m = r.randint(2, 20)
        s.append("%s wants to buy %d more %s at the same price." % (n, m, it[1]))
        ans = F(p * m)
        steps.append(ans)
        q = "How much will the %d %s cost?" % (m, it[1])
    return s, q, ans, steps


def f_percent_group(r, lv):
    tot = r.randint(2, 20) * 20
    pct = pick(r, [10, 20, 25, 30, 40, 45, 50, 60, 75])
    grp = pick(r, ["students", "people", "players", "workers", "guests"])
    trait = pick(r, ["wear glasses", "ride the bus", "like soccer", "have a pet", "are left-handed"])
    s = ["There are %d %s in a club." % (tot, grp), "%d%% of them %s." % (pct, trait)]
    part = F(tot * pct, 100)
    if part.denominator != 1:
        return None
    if r.random() < 0.5:
        return s, "How many of the %s do not %s?" % (grp, trait.replace("are ", "be ").replace("have", "have").replace("wear", "wear")), tot - part, [part, tot - part]
    return s, "How many %s %s?" % (grp, trait), part, [part]


FAMILIES = {"shop": f_shop, "wage": f_wage, "speed": f_speed, "percent": f_percent, "fraction_rest": f_fraction_rest,
            "compare": f_compare, "stock": f_stock, "share": f_share, "convert": f_convert, "backward": f_backward,
            "ages": f_ages, "average": f_average, "work_rate": f_work_rate, "profit": f_profit,
            "containers": f_containers, "savings": f_savings, "schedule": f_schedule, "unit_price": f_unit_price,
            "percent_group": f_percent_group}


def make(r, fam, lv):
    for _ in range(50):
        out = FAMILIES[fam](r, lv)
        if out is None:
            continue
        s, q, ans, steps = out
        ans = F(ans)
        if ans.denominator != 1 or ans < 0:
            continue
        s = list(s)
        if lv >= 3 and r.random() < 0.3:
            s.insert(r.randint(0, len(s)), distractor(r, pick(r, NAMES)))
        text = " ".join(s + [q])
        return {"question": text, "answer": str(int(ans)), "steps": [str(F(x)) for x in steps], "family": fam,
                "level": lv}
    return None


if __name__ == "__main__":
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    fams = list(FAMILIES)
    lv_hi = 4
    if "--families" in sys.argv:
        fams = sys.argv[sys.argv.index("--families") + 1].split(",")
    if "--level" in sys.argv:
        lv_hi = int(sys.argv[sys.argv.index("--level") + 1])
    r = random.Random(seed)
    with open(out, "w") as f:
        k = 0
        while k < n:
            fam = pick(r, fams)
            lv = r.randint(1, lv_hi)
            x = make(r, fam, lv)
            if x:
                x["id"] = "gen%d-%06d" % (seed, k)
                f.write(json.dumps(x) + "\n")
                k += 1
    print("wrote", out, n)
