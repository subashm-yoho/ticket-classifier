import os, re, json, time, csv
from google import genai
from google.genai import types
from tickets import TICKETS
from examples import EXAMPLES

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DELAY = float(os.getenv("DELAY", "5"))      # seconds between calls (free tier = 15 req/min)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

with open("prompts/base.txt", encoding="utf-8") as f:
    BASE = f.read().rstrip()


def build_prompt(examples):
    if not examples:
        return BASE + "\n"
    shots = "\n\n".join(
        f'Ticket: {t}\nOutput: {json.dumps({"category": c, "priority": p})}' for t, c, p in examples
    )
    return f"{BASE}\n\n# EXAMPLES\n{shots}\n"


def classify(system_prompt, ticket, retries=3):
    for _ in range(retries):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=f"Ticket: {ticket}",
                config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.0),
            )
            u = r.usage_metadata
            return (r.text or "").strip(), (u.prompt_token_count or 0), (u.candidates_token_count or 0)
        except Exception as e:
            print(f"  API error ({str(e)[:90]}...); waiting 30s")
            time.sleep(30)
    return "", 0, 0


def parse(raw):
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        d = json.loads(cleaned)
        return str(d.get("category", "")).strip(), str(d.get("priority", "")).strip().capitalize()
    except Exception:
        return "", ""


norm = lambda s: s.strip().lower()

wrong = list(EXAMPLES)
wrong[1] = (wrong[1][0], "Technical", "Low")

CONFIGS = [
    ("zero-shot",          0, []),
    ("2-shot",             2, EXAMPLES[:2]),
    ("3-shot",             3, EXAMPLES[:3]),
    ("5-shot",             5, EXAMPLES[:5]),
    ("5-shot reversed",    5, EXAMPLES[:5][::-1]),
    ("5-shot (1 wrong)",   5, wrong),
]

os.makedirs("prompts", exist_ok=True)
rows, summary = [], []
n = len(TICKETS)

for name, k, exs in CONFIGS:
    prompt = build_prompt(exs)
    fname = "prompts/fs_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(prompt)
    ok = 0; ptok = 0; ctok = 0; misses = []
    print(f"\n=== {name} ({fname}) ===")
    for tid, text, t_cat, t_pri in TICKETS:
        raw, pt, ct = classify(prompt, text)
        p_cat, p_pri = parse(raw)
        good = norm(p_cat) == norm(t_cat) and norm(p_pri) == norm(t_pri)
        ok += good; ptok += pt; ctok += ct
        if not good:
            misses.append(f"#{tid} pred=({p_cat},{p_pri}) true=({t_cat},{t_pri})")
        print(f"#{tid}: pred=({p_cat}, {p_pri}) true=({t_cat}, {t_pri}) {'OK' if good else 'X'} | prompt_tokens={pt}")
        rows.append([name, k, tid, t_cat, t_pri, p_cat, p_pri, good, pt, ct, raw.replace("\n", " ")])
        time.sleep(DELAY)
    summary.append((name, k, ok, ptok / n, ctok / n, misses))
    print(f"{name}: {ok}/{n} | avg prompt tokens {ptok / n:.0f}")
    with open("results.csv", "w", newline="", encoding="utf-8") as f:   # save after every config
        w = csv.writer(f)
        w.writerow(["setup", "examples", "ticket_id", "true_category", "true_priority", "pred_category",
                    "pred_priority", "correct", "prompt_tokens", "completion_tokens", "raw_output"])
        w.writerows(rows)

base_tok = summary[0][3]
with open("results.md", "w", encoding="utf-8") as f:
    f.write(f"# Few-shot results (model: {MODEL}, temperature 0, same 10 tickets)\n\n")
    f.write("| Setup | Examples | Accuracy | Tokens per call | Extra tokens vs zero-shot |\n|---|---|---|---|---|\n")
    for name, k, ok, pt, ct, misses in summary:
        f.write(f"| {name} | {k} | {ok}/{n} | {pt:.0f} | +{pt - base_tok:.0f} |\n")
    f.write("\n## Misses\n")
    for name, k, ok, pt, ct, misses in summary:
        f.write(f"- {name}: " + ("; ".join(misses) if misses else "none") + "\n")

print("\n| Setup | Examples | Accuracy | Tokens per call |")
for name, k, ok, pt, ct, misses in summary:
    print(f"| {name} | {k} | {ok}/{n} | {pt:.0f} |")
print("Saved results.csv and results.md")
