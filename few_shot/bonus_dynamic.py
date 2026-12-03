import os, re, json, time, math, csv
from collections import Counter
from google import genai
from google.genai import types
from tickets import TICKETS
from examples import EXAMPLE_POOL

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
DELAY = float(os.getenv("DELAY", "5"))
K = 3
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
with open("prompts/base.txt", encoding="utf-8") as f:
    BASE = f.read().rstrip()


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed_all(texts):
    try:
        r = client.models.embed_content(model=EMBED_MODEL, contents=texts)
        return [e.values for e in r.embeddings], "embeddings"
    except Exception as e:
        print(f"Embedding failed ({str(e)[:80]}...). Using word-overlap fallback.")
        vocab = sorted({w for t in texts for w in re.findall(r"[a-z']+", t.lower())})
        vecs = []
        for t in texts:
            c = Counter(re.findall(r"[a-z']+", t.lower()))
            vecs.append([c.get(w, 0) for w in vocab])
        return vecs, "word-overlap"


pool_texts = [e[0] for e in EXAMPLE_POOL]
ticket_texts = [t[1] for t in TICKETS]
vecs, method = embed_all(pool_texts + ticket_texts)
pool_v, ticket_v = vecs[:len(pool_texts)], vecs[len(pool_texts):]
print("Similarity method:", method)


def prompt_for(i):
    sims = sorted(range(len(pool_v)), key=lambda j: cosine(ticket_v[i], pool_v[j]))[-K:]  # most similar LAST
    shots = "\n\n".join(
        f'Ticket: {EXAMPLE_POOL[j][0]}\nOutput: {json.dumps({"category": EXAMPLE_POOL[j][1], "priority": EXAMPLE_POOL[j][2]})}'
        for j in sims)
    return f"{BASE}\n\n# EXAMPLES\n{shots}\n"


def classify(sp, ticket):
    for _ in range(3):
        try:
            r = client.models.generate_content(
                model=MODEL, contents=f"Ticket: {ticket}",
                config=types.GenerateContentConfig(system_instruction=sp, temperature=0.0))
            return (r.text or "").strip(), (r.usage_metadata.prompt_token_count or 0)
        except Exception as e:
            print(f"  API error ({str(e)[:80]}...); waiting 30s"); time.sleep(30)
    return "", 0


def parse(raw):
    try:
        d = json.loads(re.sub(r"```(?:json)?", "", raw).strip())
        return str(d.get("category", "")).strip(), str(d.get("priority", "")).strip().capitalize()
    except Exception:
        return "", ""


ok = tok = 0
rows = []
for i, (tid, text, t_cat, t_pri) in enumerate(TICKETS):
    raw, pt = classify(prompt_for(i), text)
    c, p = parse(raw)
    good = c.lower() == t_cat.lower() and p.lower() == t_pri.lower()
    ok += good; tok += pt
    print(f"#{tid}: pred=({c}, {p}) true=({t_cat}, {t_pri}) {'OK' if good else 'X'} | prompt_tokens={pt}")
    rows.append([tid, t_cat, t_pri, c, p, good, pt])
    time.sleep(DELAY)

n = len(TICKETS)
print(f"\nDynamic top-{K} ({method}): {ok}/{n} | avg prompt tokens {tok / n:.0f}")
with open("bonus_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ticket_id", "true_category", "true_priority", "pred_category", "pred_priority", "correct", "prompt_tokens"])
    w.writerows(rows)
