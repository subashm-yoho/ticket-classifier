import os, re, json, time, csv
from google import genai
from google.genai import types
from tickets import TICKETS, CATEGORIES

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
VERSIONS = ["v1", "v2", "v3"]
LABELS = {"v1": "full prompt", "v2": "no output format", "v3": "no constraints"}

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def load_prompt(v):
    with open(f"prompts/{v}.txt", encoding="utf-8") as f:
        return f.read()


def classify(system_prompt, ticket, retries=3):
    for attempt in range(retries):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=f"Ticket: {ticket}",
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt, temperature=0.0
                ),
            )
            return (r.text or "").strip()
        except Exception as e:
            print(f"  API error ({e}); retry {attempt + 1}/{retries}")
            time.sleep(5 * (attempt + 1))
    return ""


def parse(raw):
    """Return (category, priority). Strict JSON first, then lenient text matching."""
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        d = json.loads(cleaned)
        return str(d.get("category", "")).strip(), str(d.get("priority", "")).strip().capitalize()
    except Exception:
        pass
    low = raw.lower()
    cat = next((c for c in CATEGORIES if c.lower() in low), "")
    m = re.search(r"priority\W{0,6}(high|medium|low)", low) or re.search(r"\b(high|medium|low)\b", low)
    pri = m.group(1).capitalize() if m else ""
    return cat, pri


def norm(s):
    return s.strip().lower()


rows, summary = [], {}
for v in VERSIONS:
    prompt = load_prompt(v)
    both = cat_ok = pri_ok = 0
    print(f"\n=== {v} ({LABELS[v]}) ===")
    for tid, text, t_cat, t_pri in TICKETS:
        raw = classify(prompt, text)
        p_cat, p_pri = parse(raw)
        c_ok, p_ok = norm(p_cat) == norm(t_cat), norm(p_pri) == norm(t_pri)
        cat_ok += c_ok; pri_ok += p_ok; both += (c_ok and p_ok)
        clean_json = bool(re.fullmatch(r'\{.*\}', raw.strip(), re.S))
        print(f"#{tid}: pred=({p_cat}, {p_pri}) true=({t_cat}, {t_pri}) "
              f"{'OK' if c_ok and p_ok else 'X'} | raw_len={len(raw)}")
        rows.append([v, tid, t_cat, t_pri, p_cat, p_pri, c_ok, p_ok, clean_json,
                     raw.replace("\n", " ")])
        time.sleep(1)  # be gentle with free-tier rate limits
    n = len(TICKETS)
    summary[v] = (both, cat_ok, pri_ok, n)
    print(f"{v}: {both}/{n} fully correct | category {cat_ok}/{n} | priority {pri_ok}/{n}")

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["version", "ticket_id", "true_category", "true_priority", "pred_category",
                "pred_priority", "category_ok", "priority_ok", "clean_json", "raw_output"])
    w.writerows(rows)

line = " | ".join(f"{v} ({LABELS[v]}): {s[0]}/{s[3]}" for v, s in summary.items())
with open("results.md", "w", encoding="utf-8") as f:
    f.write(f"# Zero-shot accuracy (model: {MODEL})\n\n{line}\n\n")
    f.write("| Version | Fully correct | Category | Priority |\n|---|---|---|---|\n")
    for v, s in summary.items():
        f.write(f"| {v} ({LABELS[v]}) | {s[0]}/{s[3]} | {s[1]}/{s[3]} | {s[2]}/{s[3]} |\n")
print("\n" + line)
print("Saved results.csv and results.md")
