"""
Score evaluation samples and draw the comparison chart.

Every metric is a simple, transparent heuristic, not a linguist's judgement.
That is why real cordel from data/cordel/ goes through the same code: if a
metric scored real poets badly, the metric would be the thing that is broken.

    python scripts/score_eval.py samples.jsonl --out results/manaca
    python scripts/score_eval.py samples.jsonl --out results/manaca --blind   # export for blind rating
    python scripts/score_eval.py samples.jsonl --out results/manaca --ratings ratings.jsonl

All text is lowercased first (Manacá only writes lowercase). Intervals are 95%
bootstrap intervals, resampling whole prompts, since samples from one prompt
are not independent.
"""

import argparse
import glob
import json
import os
import random
import re
import unicodedata

ROOT = os.path.join(os.path.dirname(__file__), "..")
VOWELS = "aeiouáàâãéêíóôõúü"
ACUTE = "áéíóúâêô"
WORD = re.compile(r"[a-zà-öø-ÿ]+")


# ---------------- Portuguese syllables, stress and rhyme -----------------

def nuclei(word):
    """Indexes of the syllable nuclei. i/u after another vowel is a glide (diphthong)
    unless it closes its own syllable, as in ra-iz, ru-im, ra-i-nha."""
    w = re.sub(r"qu(?=[eiéêí])", "q_", word)
    w = re.sub(r"gu(?=[eiéêí])", "g_", w)
    w = re.sub(r"qu(?=[aoáó])", "q_", w)
    out = []
    for i, c in enumerate(w):
        if c not in VOWELS:
            continue
        if c in "iu" and i and w[i - 1] in VOWELS and w[i - 1] != c:
            rest = w[i + 1:]
            closes = rest.startswith("nh") or (
                rest[:1] in ("l", "m", "n", "r", "z") and (len(rest) == 1 or rest[1] not in VOWELS))
            if not closes and i - 1 in out:
                continue
        out.append(i)
    return out


def stressed(word):
    """Which nucleus (position in the nuclei list) carries the stress."""
    n = nuclei(word)
    if len(n) <= 1:
        return 0
    for marks in (ACUTE, "ãõ"):
        for k, i in enumerate(n):
            if word[i] in marks:
                return k
    paroxytone = re.search(r"([aeo]s?|am|em|ens)$", word)
    return len(n) - 2 if paroxytone else len(n) - 1


def poetic_syllables(line):
    """Cordel counting: join a final vowel with the next word's vowel, stop at the last stress."""
    words = [w for w in WORD.findall(line.lower()) if nuclei(w)]
    if not words:
        return 0
    total = 0
    for k, w in enumerate(words):
        total += len(nuclei(w))
        if k and words[k - 1][-1] in VOWELS and w.lstrip("h")[:1] in VOWELS:
            total -= 1
    last = words[-1]
    return total - (len(nuclei(last)) - 1 - stressed(last))


def rhyme_key(word):
    """Sound from the stressed vowel to the end, spelled consistently."""
    n = nuclei(word)
    if not n:
        return ""
    tail = word[n[stressed(word)]:]
    tail = re.sub(r"c(?=[eiéêí])", "s", tail).replace("ç", "s").replace("ss", "s").replace("z", "s")
    tail = re.sub(r"g(?=[eiéêí])", "j", tail).replace("h", "")
    tail = tail.replace("ã", "A").replace("õ", "O")
    tail = "".join(c for c in unicodedata.normalize("NFD", tail) if not unicodedata.combining(c))
    return re.sub(r"(.)\1", r"\1", tail)


def rhymes(a, b):
    return a != b and rhyme_key(a) != "" and rhyme_key(a) == rhyme_key(b)


# ---------------- per-sample measurements ---------------------------------

def normal(line):
    return " ".join(WORD.findall(line.lower()))


def stanzas(text, truncated=False):
    blocks = [[l.strip() for l in b.split("\n") if normal(l)]
              for b in re.split(r"\n\s*\n", text.lower())]
    blocks = [b for b in blocks if b]
    if truncated and blocks:            # the token limit cut the last line
        blocks[-1] = blocks[-1][:-1]
    return [b for b in blocks if b]


def measure(text, truncated, seen_lines):
    """Each metric as (hits, total) so that a prompt's samples pool correctly."""
    st = stanzas(text, truncated)
    lines = [l for b in st for l in b]
    ends = [(WORD.findall(l) or [""])[-1] for l in lines]
    n = len(lines)
    rhymed = sum(any(rhymes(ends[i], ends[j])
                     for j in range(max(0, i - 3), min(n, i + 4)) if j != i)
                 for i in range(n))
    verse = n >= 4 and sum(len(l) for l in lines) / n <= 55
    norm = [normal(l) for l in lines]
    long = [l for l in norm if len(l.split()) >= 4]
    return {
        "verse": (int(verse), 1),
        "meter": (sum(6 <= poetic_syllables(l) <= 8 for l in lines), n),
        "rhyme": (rhymed, n),
        "stanza": (sum(len(b) in (4, 6, 7, 10) for b in st), len(st)),
        "repeat": (n - len(set(norm)), n),
        "copied": (sum(l in seen_lines for l in long), len(long)),
    }


METRICS = [  # key, chart title, higher is better, show the real-cordel reference
    ("verse", "Written as verse (share of poems)", True, True),
    ("stanza", "Stanzas of classic length (4, 6, 7, 10)", True, True),
    ("meter", "Lines with 7 ± 1 poetic syllables", True, True),
    ("rhyme", "Lines rhyming with a nearby line", True, True),
    ("repeat", "Repeated lines (lower is better)", False, True),
    ("copied", "Lines copied from training data (lower is better)", False, False),
]
JUDGED = [
    ("topic", "On topic (blind AI rating)", True, False),
    ("coherence", "Coherence (blind AI rating, 1–5 as %)", True, False),
]


# ---------------- data -----------------------------------------------------

def training_lines():
    seen = set()
    for f in ("sft.jsonl", "sft_v2.jsonl"):
        for row in open(os.path.join(ROOT, "data", f), encoding="utf-8"):
            seen.update(normal(l) for l in json.loads(row)["response"].split("\n"))
    for f in glob.glob(os.path.join(ROOT, "data", "cordel", "*.txt")):
        seen.update(normal(l) for l in open(f, encoding="utf-8"))
    seen.discard("")
    return seen


def real_cordel():
    """Stanza pairs from each folheto, grouped by folheto (the bootstrap unit)."""
    groups = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "cordel", "*.txt"))):
        text = "".join(l for l in open(f, encoding="utf-8") if not l.startswith("#"))
        st = [b for b in stanzas(text) if len(b) >= 4]
        groups.append([measure("\n\n".join("\n".join(b) for b in st[i:i + 2]), False, set())
                       for i in range(0, len(st), 2)])
    return [g for g in groups if g]


# ---------------- statistics -----------------------------------------------

def rate(groups, key):
    hits = sum(m[key][0] for g in groups for m in g)
    total = sum(m[key][1] for g in groups for m in g)
    return hits / total if total else 0.0


def interval(values):
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def bootstrap(groups, key, reps=4000):
    rng = random.Random(1337)
    return interval([rate(rng.choices(groups, k=len(groups)), key) for _ in range(reps)])


def paired_difference(a, b, key, reps=4000):
    """b - a, resampling the same prompts for both models."""
    rng = random.Random(1337)
    ids = range(len(a))
    diffs = []
    for _ in range(reps):
        pick = rng.choices(ids, k=len(a))
        diffs.append(rate([b[i] for i in pick], key) - rate([a[i] for i in pick], key))
    return rate(b, key) - rate(a, key), interval(diffs)


# ---------------- blind rating ---------------------------------------------

def sample_key(s):
    return f"{s['model']}|{s['setting']}|{s['prompt_id']}|{s['sample']}"


def export_blind(samples, out):
    """Shuffled, lowercased, unlabeled poems for the rater; the key stays in a separate file."""
    order = list(samples)
    random.Random(7).shuffle(order)
    with open(os.path.join(out, "blind.txt"), "w", encoding="utf-8") as f:
        for i, s in enumerate(order):
            f.write(f"### {i} | {s['prompt']}\n{s['text'].lower()}\n\n")
    with open(os.path.join(out, "blind_key.json"), "w") as f:
        json.dump([sample_key(s) for s in order], f)


def load_ratings(path, out):
    """ratings.jsonl lines: {"id": 0, "topic": 0|1, "coherence": 1..5}"""
    key = json.load(open(os.path.join(out, "blind_key.json")))
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ratings = {key[r["id"]]: {"topic": (r["topic"], 1), "coherence": (r["coherence"] - 1, 4)}
               for r in rows}
    assert len(ratings) == len(key), f"{len(ratings)} ratings for {len(key)} samples"
    return ratings


# ---------------- chart ----------------------------------------------------

def draw(results, metrics, labels, footnote, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    colors = ["#257de0", "#f47230"]
    rows = (len(metrics) + 1) // 2
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(rows, 2, figsize=(10, 1.75 * rows + 2.2), dpi=200)
    for ax, (key, title, _, with_ref) in zip(axes.flat, metrics):
        for y, (label, color) in enumerate(zip(labels, colors)):
            value, (lo, hi) = results[key][label]
            ax.plot([lo * 100, hi * 100], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(value * 100, y, "o", color=color, ms=8, mec="white", mew=1.5)
            ax.annotate(f"{value * 100:.0f}%", (value * 100, y), xytext=(0, 7),
                        textcoords="offset points", ha="center", color=ink, fontsize=9)
        if with_ref and "real" in results[key]:
            value = results[key]["real"][0] * 100
            ax.axvline(value, color=muted, lw=1, ls=(0, (4, 3)))
            ax.annotate(f"real cordel {value:.0f}%", (value, 1.62), ha="center", color=muted, fontsize=7.5,
                        bbox=dict(fc="white", ec="none", pad=1))
        ax.set_title(title, loc="left", fontsize=10, color=ink, pad=8)
        ax.set_xlim(-6, 106)
        ax.set_ylim(1.9, -0.7)
        ax.set_yticks(range(len(labels)), labels, fontsize=9, color=ink)
        ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)], fontsize=8, color=muted)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    height = fig.get_figheight()
    fig.suptitle("Cordel generation: two small Portuguese models after the same fine-tuning",
                 x=0.02, y=1 - 0.2 / height, ha="left", fontsize=13, color=ink, weight="bold")
    fig.text(0.02, 1 - 0.52 / height, "Dot = result, line = 95% confidence interval",
             fontsize=9, color=muted)
    fig.text(0.02, 0.12 / height, footnote, fontsize=7.5, color=muted, linespacing=1.6)
    fig.tight_layout(rect=(0, 0.95 / height, 1, 1 - 0.6 / height), h_pad=1.6, w_pad=2.5)
    fig.savefig(path, facecolor="white")


# ---------------- main -----------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="v2.1,manaca", help="baseline,challenger")
    ap.add_argument("--names", default="v2.1 (Tucano 1.1B),Manacá 1.7B")
    ap.add_argument("--setting", default="0.7:1.2", help="headline sampling setting")
    ap.add_argument("--blind", action="store_true", help="write blind.txt and stop")
    ap.add_argument("--ratings", help="blind ratings JSONL")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    every = [json.loads(l) for l in open(a.samples, encoding="utf-8") if l.strip()]
    samples = [s for s in every if s["setting"] == a.setting]
    if a.blind:
        export_blind(samples, a.out)
        print(f"{len(samples)} samples -> {a.out}/blind.txt")
        return

    models, names = a.models.split(","), a.names.split(",")
    ratings = load_ratings(a.ratings, a.out) if a.ratings else None
    metrics = METRICS + (JUDGED if ratings else [])
    seen, real = training_lines(), real_cordel()

    for setting in dict.fromkeys(s["setting"] for s in every):
        headline = setting == a.setting
        used = metrics if headline else METRICS
        groups = {}
        for m in models:
            per_prompt = {}
            for s in every:
                if s["model"] == m and s["setting"] == setting:
                    row = measure(s["text"], s["hit_limit"], seen)
                    if headline and ratings:
                        row.update(ratings[sample_key(s)])
                    per_prompt.setdefault(s["prompt_id"], []).append(row)
            groups[m] = [per_prompt[i] for i in sorted(per_prompt)]
        assert len(groups[models[0]]) == len(groups[models[1]]), "models have different prompts"

        results, table = {}, []
        for key, title, _, with_ref in used:
            results[key] = {n: (rate(groups[m], key), bootstrap(groups[m], key))
                            for m, n in zip(models, names)}
            if with_ref:
                results[key]["real"] = (rate(real, key), bootstrap(real, key))
            diff, (lo, hi) = paired_difference(groups[models[0]], groups[models[1]], key)
            verdict = "clear" if lo > 0 or hi < 0 else "not distinguishable"
            cells = [f"{v * 100:5.1f}% [{l * 100:.0f}–{h * 100:.0f}]"
                     for v, (l, h) in (results[key][n] for n in names)]
            ref = f"{results[key]['real'][0] * 100:.1f}%" if with_ref else "—"
            table.append(f"| {title} | {cells[0]} | {cells[1]} | {ref} | "
                         f"{diff * 100:+.1f} [{lo * 100:+.0f}, {hi * 100:+.0f}] {verdict} |")

        head = (f"Sampling temperature:repetition_penalty = {setting}\n\n"
                f"| Metric | {names[0]} | {names[1]} | Real cordel | Difference in points |\n"
                "|---|---|---|---|---|\n")
        report = head + "\n".join(table) + "\n"
        print(report)
        tag = setting.replace(":", "_")
        with open(os.path.join(a.out, f"metrics_{tag}.md"), "w", encoding="utf-8") as f:
            f.write(report)

        if headline:
            prompts, per = len(groups[models[0]]), len(groups[models[0]][0])
            temp, rep = setting.split(":")
            foot = (f"{prompts} held-out prompts × {per} samples per model. Temperature {temp}, "
                    f"repetition penalty {rep}. Same data and LoRA recipe.\n"
                    "Rhyme, meter and stanza shape are automatic heuristics, checked against "
                    "public-domain cordel (dashed line). Text lowercased."
                    + ("\nOn topic and coherence: rated by an AI (Claude) without knowing which model wrote what."
                       if ratings else ""))
            draw(results, metrics, names, foot, os.path.join(a.out, "comparison.png"))


if __name__ == "__main__":
    main()
