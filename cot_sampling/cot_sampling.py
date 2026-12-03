import os, re, time, csv, itertools
from google import genai
from google.genai import types

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DELAY = float(os.getenv("DELAY", "5"))            
RUNS = 5
STATE = {"think_off": os.getenv("THINK_OFF", "1") == "1"}   
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

PROBLEMS = [
    (1, "hard", "A notebook and a pen cost 110 cents in total. The notebook costs 100 cents more than the pen. How many cents does the pen cost?", 5),
    (2, "hard", "A patch of lily pads doubles in size every day. It takes 48 days to cover the whole lake. How many days does it take to cover half of the lake?", 47),
    (3, "hard", "A shop sells pencils at 3 for $2. Ravi buys 18 pencils and gets a 10% discount on the total. How many dollars does he pay?", 10.8),
    (4, "hard", "5 machines take 5 minutes to make 5 widgets. How many minutes would 100 machines take to make 100 widgets?", 5),
    (5, "hard", "A train leaves at 9:15, travels 2 hours 50 minutes, stops for 25 minutes, then travels another 1 hour 40 minutes. How many minutes after 12:00 noon does it arrive?", 130),
    (6, "easy", "A pack has 12 pens. How many pens are in 3 packs?", 36),
    (7, "easy", "What is 15% of 200?", 30),
]
PLAIN = "Solve this problem. Do not show any working. Reply with only one line in the form 'Answer: <number>'.\n\nProblem: {q}"
COT = "Solve this problem. Think step by step, then finish with a final line in the form 'Answer: <number>'.\n\nProblem: {q}"

CREATIVE = "Write ONE opening sentence for a story about a lighthouse keeper who finds a message in a bottle. Reply with only the sentence."


def make_config(temperature, top_p, max_tokens):
    kw = dict(temperature=temperature, max_output_tokens=max_tokens)
    if top_p is not None:
        kw["top_p"] = top_p
    if STATE["think_off"] and hasattr(types, "ThinkingConfig"):
        kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kw)


def generate(prompt, temperature, top_p=None, max_tokens=1000, retries=4):
    for _ in range(retries):
        try:
            r = client.models.generate_content(model=MODEL, contents=prompt,
                                               config=make_config(temperature, top_p, max_tokens))
            u = r.usage_metadata
            out = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
            return (r.text or "").strip(), out
        except Exception as e:
            msg = str(e)
            if STATE["think_off"] and "think" in msg.lower():
                print("  thinking config not supported by this model; continuing without it")
                STATE["think_off"] = False
                continue
            print(f"  API error ({msg[:90]}...); waiting 30s")
            time.sleep(30)
    return "", 0


def extract_number(text):
    m = re.findall(r"answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def words(s):
    return set(re.findall(r"[a-z']+", s.lower()))


def avg_similarity(outs):
    pairs = list(itertools.combinations(outs, 2))
    if not pairs:
        return 1.0
    vals = []
    for a, b in pairs:
        wa, wb = words(a), words(b)
        vals.append(len(wa & wb) / len(wa | wb) if wa | wb else 1.0)
    return sum(vals) / len(vals)

print("=== Part A: with vs without 'Think step by step' (temperature 0) ===")
cot_rows = []
for pid, group, q, expected in PROBLEMS:
    row = [pid, group, expected]
    for label, template in (("plain", PLAIN), ("cot", COT)):
        text, toks = generate(template.format(q=q), temperature=0.0)
        got = extract_number(text)
        ok = got is not None and abs(got - expected) < 0.01
        row += [got, ok, toks, text.replace("\n", " ")]
        print(f"#{pid} [{group}] {label:5}: got={got} expected={expected} {'OK' if ok else 'X'} | output_tokens={toks}")
        time.sleep(DELAY)
    cot_rows.append(row)

with open("results_cot.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "group", "expected", "plain_answer", "plain_correct", "plain_output_tokens", "plain_text",
                "cot_answer", "cot_correct", "cot_output_tokens", "cot_text"])
    w.writerows(cot_rows)


def summarize(group):
    rs = [r for r in cot_rows if group is None or r[1] == group]
    n = len(rs)
    return (n, sum(r[4] for r in rs), sum(r[8] for r in rs),
            sum(r[5] for r in rs) / n, sum(r[9] for r in rs) / n)

print("\n=== Part B: temperature 0 / 0.7 / 1.2 ===")
temp_results = {}
for t in (0.0, 0.7, 1.2):
    outs = []
    for i in range(RUNS):
        text, _ = generate(CREATIVE, temperature=t, max_tokens=400)
        outs.append(text)
        print(f"T={t} run{i + 1}: {text}")
        time.sleep(DELAY)
    temp_results[t] = outs

print("\n=== Part C: top_p 0.3 vs 0.95 at temperature 1.0 ===")
topp_results = {}
for p in (0.3, 0.95):
    outs = []
    for i in range(RUNS):
        text, _ = generate(CREATIVE, temperature=1.0, top_p=p, max_tokens=400)
        outs.append(text)
        print(f"top_p={p} run{i + 1}: {text}")
        time.sleep(DELAY)
    topp_results[p] = outs

with open("results_sampling.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experiment", "temperature", "top_p", "run", "output"])
    for t, outs in temp_results.items():
        for i, o in enumerate(outs, 1):
            w.writerow(["temperature", t, "default", i, o])
    for p, outs in topp_results.items():
        for i, o in enumerate(outs, 1):
            w.writerow(["top_p", 1.0, p, i, o])

with open("results.md", "w", encoding="utf-8") as f:
    f.write(f"# Task 3 results (model: {MODEL}, hidden thinking off: {STATE['think_off']})\n\n")
    f.write("## A. Chain-of-thought (temperature 0)\n\n")
    f.write("| Problem | Expected | No CoT answer | No CoT ok | No CoT tokens | CoT answer | CoT ok | CoT tokens |\n|---|---|---|---|---|---|---|---|\n")
    for r in cot_rows:
        f.write(f"| #{r[0]} ({r[1]}) | {r[2]} | {r[3]} | {'yes' if r[4] else 'NO'} | {r[5]} | {r[7]} | {'yes' if r[8] else 'NO'} | {r[9]} |\n")
    f.write("\n| Group | Problems | No CoT accuracy | CoT accuracy | No CoT avg tokens | CoT avg tokens |\n|---|---|---|---|---|---|\n")
    for g, label in (("hard", "5 word problems"), ("easy", "2 easy controls"), (None, "all 7")):
        n, p_ok, c_ok, p_tok, c_tok = summarize(g)
        f.write(f"| {label} | {n} | {p_ok}/{n} | {c_ok}/{n} | {p_tok:.0f} | {c_tok:.0f} |\n")

    f.write("\n## B. Temperature (5 runs each, same prompt)\n\n")
    f.write("| Temperature | Unique outputs | Avg similarity (1.0 = identical) | Avg words |\n|---|---|---|---|\n")
    for t, outs in temp_results.items():
        f.write(f"| {t} | {len(set(outs))}/{RUNS} | {avg_similarity(outs):.2f} | {sum(len(o.split()) for o in outs) / RUNS:.0f} |\n")
    f.write("\n## C. top_p (temperature 1.0, 5 runs each)\n\n")
    f.write("| top_p | Unique outputs | Avg similarity (1.0 = identical) | Avg words |\n|---|---|---|---|\n")
    for p, outs in topp_results.items():
        f.write(f"| {p} | {len(set(outs))}/{RUNS} | {avg_similarity(outs):.2f} | {sum(len(o.split()) for o in outs) / RUNS:.0f} |\n")
    f.write("\n## Raw outputs\n")
    for t, outs in temp_results.items():
        f.write(f"\n### temperature {t}\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(outs, 1)) + "\n")
    for p, outs in topp_results.items():
        f.write(f"\n### temperature 1.0, top_p {p}\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(outs, 1)) + "\n")

print("\n--- SUMMARY ---")
for g, label in (("hard", "5 word problems"), ("easy", "2 easy controls")):
    n, p_ok, c_ok, p_tok, c_tok = summarize(g)
    print(f"{label}: no CoT {p_ok}/{n} ({p_tok:.0f} tok) | CoT {c_ok}/{n} ({c_tok:.0f} tok)")
for t, outs in temp_results.items():
    print(f"temperature {t}: unique {len(set(outs))}/{RUNS}, similarity {avg_similarity(outs):.2f}")
for p, outs in topp_results.items():
    print(f"top_p {p}: unique {len(set(outs))}/{RUNS}, similarity {avg_similarity(outs):.2f}")
print("Saved results.md, results_cot.csv, results_sampling.csv")
