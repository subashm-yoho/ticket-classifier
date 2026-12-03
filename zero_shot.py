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


def parse_strict(raw):
    """Output must be exactly a JSON object with valid category + priority."""
    try:
        d = json.loads(raw)
        cat, pri = str(d["category"]).strip(), str(d["priority"]).strip().capitalize()
        if cat in CATEGORIES and pri in ("High", "Medium", "Low"):
            return cat, pri
    except Exception:
        pass
    return None


def parse_lenient(raw):
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        d = json.loads(cleaned)
        return str(d.get("category", "")).strip(), str(d.get("priority", "")).strip().capitalize()
    except Exception:
        pass
    low = raw.lower()
    cat = next((c for c in CATEGORIES if c.lower() in low), "")
    m = re.search(r"priority\W{0,6}(high|medium|low)", low) or re.search(r"\b(high|medium|low)\b", low)
    return cat, (m.group(1).capitalize() if m else "")


norm = lambda s: s.strip().lower()
rows, summary = [], {}
n = len(TICKETS)

for v in VERSIONS:
    prompt = load_prompt(v)
    len_ok = strict_ok = fmt_ok = 0
    print(f"\n=== {v} ({LABELS[v]}) ===")
    for tid, text, t_cat, t_pri in TICKETS:
        raw = classify(prompt, text)
        p_cat, p_pri = parse_lenient(raw)
        lenient = norm(p_cat) == norm(t_cat) and norm(p_pri) == norm(t_pri)
        s = parse_strict(raw)
        strict = bool(s) and norm(s[0]) == norm(t_cat) and norm(s[1]) == norm(t_pri)
        len_ok += lenient; strict_ok += strict; fmt_ok += bool(s)
        print(f"#{tid}: pred=({p_cat}, {p_pri}) true=({t_cat}, {t_pri}) "
              f"lenient={'OK' if lenient else 'X'} strict={'OK' if strict else 'X'} len={len(raw)}")
        rows.append([v, tid, t_cat, t_pri, p_cat, p_pri, lenient, strict, bool(s), raw.replace("\n", " ")])
        time.sleep(1)
    summary[v] = (len_ok, strict_ok, fmt_ok)
    print(f"{v}: lenient {len_ok}/{n} | strict {strict_ok}/{n} | valid JSON {fmt_ok}/{n}")

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["version", "ticket_id", "true_category", "true_priority", "pred_category",
                "pred_priority", "lenient_ok", "strict_ok", "valid_json", "raw_output"])
    w.writerows(rows)

line = " | ".join(f"{v} ({LABELS[v]}): {s[0]}/{n}" for v, s in summary.items())
with open("results.md", "w", encoding="utf-8") as f:
    f.write(f"# Zero-shot accuracy (model: {MODEL})\n\nLenient: {line}\n\n")
    f.write("| Version | Lenient | Strict (pure JSON) | Valid JSON output |\n|---|---|---|---|\n")
    for v, s in summary.items():
        f.write(f"| {v} ({LABELS[v]}) | {s[0]}/{n} | {s[1]}/{n} | {s[2]}/{n} |\n")
print("\nLenient:", line)
print("Strict :", " | ".join(f"{v}: {s[1]}/{n}" for v, s in summary.items()))
print("Saved results.csv and results.md")
