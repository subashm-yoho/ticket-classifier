import os, re, json, time, csv
from pydantic import BaseModel, ConfigDict, Field
from google import genai
from google.genai import types

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DELAY = float(os.getenv("DELAY", "5"))          
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class Resume(BaseModel):                          
    model_config = ConfigDict(strict=True)
    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    years_experience: float = Field(ge=0)


class ResumeC(Resume):                           
    confidence: float = Field(ge=0, le=1)


class ResumeSchema(BaseModel):                  
    name: str
    skills: list[str]
    years_experience: float

RESUMES = [
    ("Arun Kumar is a software engineer with 5 years of experience in Python, Django and PostgreSQL. He has worked at two startups building REST APIs.",
     "Arun Kumar", ["Python", "Django", "PostgreSQL"], 5, 0.5),
    ("Divya Lakshmi has spent 3 years as a data analyst using Excel, SQL and Power BI. Before that she completed a 6-month internship.",
     "Divya Lakshmi", ["Excel", "SQL", "Power BI"], 3, 0.5),
    ("Mohammed Rafi, a DevOps engineer with 7 years of experience, works with Docker, Kubernetes, Terraform and AWS.",
     "Mohammed Rafi", ["Docker", "Kubernetes", "Terraform", "AWS"], 7, 0.5),
    ("Sneha Reddy is a fresher who recently graduated in ECE. She knows Python, C and basic machine learning, and has no work experience.",
     "Sneha Reddy", ["Python", "C", "machine learning"], 0, 0.5),
    ("With over a decade in the industry, Vikram Singh leads a team of 12 engineers and is an expert in Java, Spring Boot and microservices.",
     "Vikram Singh", ["Java", "Spring Boot", "microservices"], 10, 1),
]

AMBIGUOUS = [
    ("Priya Nair is a data engineer. She joined her first company in 2018 and still works there.",
     "Priya Nair", [], 8, 1),
    ("Karan Mehta, backend developer. Two years at Zoho, then three years at Freshworks, and two of those years overlapped with freelance work.",
     "Karan Mehta", [], 5, 0.5),
    ("Meera Iyer has worked with Python, Excel and SQL. Her resume does not list any employment dates.",
     "Meera Iyer", ["Python", "Excel", "SQL"], 0, 0.5),
    ("Rahul Das, a network engineer with CCNA certification and 4 years of experience.",
     "Rahul Das", ["CCNA"], 4, 0.5),
    ("Anjali, ML engineer, spent 18 months at a startup using PyTorch and TensorFlow.",
     "Anjali", ["PyTorch", "TensorFlow"], 1.5, 0.5),
]

def generate(prompt, json_mode=False, schema=None, retries=4):
    cfg = dict(temperature=0.0, max_output_tokens=1500)
    if json_mode or schema:
        cfg["response_mime_type"] = "application/json"
    if schema:
        cfg["response_schema"] = schema
    for _ in range(retries):
        try:
            r = client.models.generate_content(model=MODEL, contents=prompt,
                                               config=types.GenerateContentConfig(**cfg))
            return (r.text or "").strip(), None
        except Exception as e:
            msg = str(e)
            if any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                print(f"  rate limit / busy ({msg[:60]}...); waiting 30s")
                time.sleep(30)
                continue
            return "", msg[:200]
    return "", "retries exhausted"


def strip_fences(s):
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
    return m.group(1).strip() if m else s


def skill_found(expected, predicted_list):
    pat = r"(?<![a-z0-9+#])" + re.escape(expected.lower()) + r"(?![a-z0-9+#])"
    return any(re.search(pat, s.lower()) for s in predicted_list)


def is_correct(obj, exp):
    _, name, skills, years, tol = exp
    n_ok = name.lower() in obj.name.lower() or obj.name.lower() in name.lower()
    s_ok = all(skill_found(s, obj.skills) for s in skills)
    y_ok = abs(obj.years_experience - years) <= tol
    return n_ok and s_ok and y_ok


def evaluate(raw, exp, model_cls=Resume):
    res = dict(strict_json=False, fence_json=False, pydantic=False, correct=False, parsed=None, error="")
    try:
        json.loads(raw)
        res["strict_json"] = True               
    except Exception:
        pass
    try:
        data = json.loads(strip_fences(raw))    
        res["fence_json"] = True
    except Exception:
        res["error"] = "invalid JSON"
        return res
    try:
        obj = model_cls.model_validate(data)    
        res["pydantic"] = True
        res["parsed"] = obj
    except Exception as e:
        first = str(e).splitlines()
        res["error"] = "schema: " + (first[1] if len(first) > 1 else first[0])[:80]
        return res
    res["correct"] = is_correct(obj, exp)
    return res


def run_set(label, template, items, json_mode=False, schema=None, model_cls=Resume):
    c = dict(strict=0, fence=0, pyd=0, correct=0)
    rows, sample = [], ""
    for i, exp in enumerate(items, 1):
        raw, err = generate(template.replace("<<RESUME>>", exp[0]), json_mode, schema)
        if err and schema is not None:
            print(f"  schema mode not supported by this model/SDK: {err}")
            return None
        ev = evaluate(raw, exp, model_cls)
        c["strict"] += ev["strict_json"]; c["fence"] += ev["fence_json"]
        c["pyd"] += ev["pydantic"]; c["correct"] += ev["correct"]
        if not (ev["strict_json"] and ev["pydantic"]) and not sample:
            sample = (raw or f"[API error: {err}]").replace("\n", " ")[:160]
        print(f"{label} #{i}: strict_json={ev['strict_json']} pydantic={ev['pydantic']} "
              f"correct={ev['correct']} {ev['error']}")
        rows.append([label, i, ev["strict_json"], ev["fence_json"], ev["pydantic"], ev["correct"],
                     ev["error"], raw.replace("\n", " ")])
        time.sleep(DELAY)
    return c, rows, sample

n = len(RESUMES)

BASE = ("Extract the name, skills (a list) and years_experience from this resume paragraph "
        "and give it as JSON.\n\nResume: <<RESUME>>")
print("=== Part 1: plain prompting vs JSON mode ===")
part1, part1_rows = [], []
for label, jm, sch in (("plain prompting", False, None),
                       ("JSON mode (mime type)", True, None),
                       ("JSON mode + schema", True, ResumeSchema)):
    out = run_set(label, BASE, RESUMES, json_mode=jm, schema=sch)
    if out is None:
        part1.append((label, None, ""))
        continue
    c, rows, sample = out
    part1.append((label, c, sample))
    part1_rows += rows

with open("results_part1.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mode", "resume", "strict_json", "json_after_fence_strip", "pydantic_valid", "correct", "error", "raw_output"])
    w.writerows(part1_rows)

PAIRS = [
    ("1 vague instruction",
     "Give me the key details from this resume as JSON.\n\nResume: <<RESUME>>",
     "Extract exactly these fields from the resume: name (string), skills (list of strings, one skill per item), "
     "years_experience (number). Return only a JSON object with exactly these three keys, no markdown, no extra text.\n\n"
     "Resume: <<RESUME>>"),
    ("2 no output format",
     "Extract the name, the skills and the years of experience from this resume.\n\nResume: <<RESUME>>",
     "Extract the name, the skills and the years of experience from this resume.\n"
     "Output format: a single JSON object, no markdown fences, no text before or after it:\n"
     '{"name": "<string>", "skills": ["<string>", "<string>"], "years_experience": <number>}\n\n'
     "Resume: <<RESUME>>"),
    ("3 no examples",
     "Return JSON with keys name, skills and years_experience for this resume. Return only the JSON.\n\nResume: <<RESUME>>",
     "Return JSON with keys name, skills and years_experience for this resume. Return only the JSON, no markdown.\n"
     "years_experience must be a plain number (use 4.5 for 4 years and 6 months). skills must be a list of short strings.\n\n"
     "Example resume: Ritu Sharma is a QA engineer with 4 years of experience in Selenium and Jira, and about six months of API testing.\n"
     'Example output: {"name": "Ritu Sharma", "skills": ["Selenium", "Jira", "API testing"], "years_experience": 4.5}\n\n'
     "Resume: <<RESUME>>"),
    ("4 conflicting instructions",
     "Return only valid JSON with keys name, skills and years_experience. Explain your reasoning step by step before "
     "the JSON. Do not write anything except the JSON.\n\nResume: <<RESUME>>",
     "Return only valid JSON with keys name, skills (list of strings) and years_experience (number). "
     "Do not explain anything. No markdown, no text before or after the JSON.\n\nResume: <<RESUME>>"),
]
print("\n=== Part 2: bad prompts vs rewrites (plain mode, no JSON mode) ===")
part2, part2_rows = [], []
for name, bad, good in PAIRS:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    open(f"prompts/bad_{slug}.txt", "w", encoding="utf-8").write(bad)
    open(f"prompts/good_{slug}.txt", "w", encoding="utf-8").write(good)
    res = []
    for version, tpl in (("bad", bad), ("rewritten", good)):
        c, rows, sample = run_set(f"{name} [{version}]", tpl, RESUMES)
        res.append((version, c, sample))
        part2_rows += rows
    part2.append((name, res))

with open("results_prompts.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["prompt", "resume", "strict_json", "json_after_fence_strip", "pydantic_valid", "correct", "error", "raw_output"])
    w.writerows(part2_rows)

CONF = ("Extract the name, skills (a list) and years_experience from this resume paragraph. "
        "Also add confidence: a number from 0 to 1 for how sure you are that ALL fields are correct. "
        'Return only JSON like {"name": "...", "skills": ["..."], "years_experience": 0, "confidence": 0.0}\n\n'
        "Resume: <<RESUME>>")
print("\n=== Bonus: confidence field ===")
bonus = []
for group, items in (("clear", RESUMES), ("ambiguous", AMBIGUOUS)):
    for i, exp in enumerate(items, 1):
        raw, err = generate(CONF.replace("<<RESUME>>", exp[0]), json_mode=True)
        ev = evaluate(raw, exp, ResumeC)
        conf = ev["parsed"].confidence if ev["parsed"] else None
        bonus.append((group, i, ev["correct"], conf, raw.replace("\n", " ")))
        print(f"{group} #{i}: correct={ev['correct']} confidence={conf}")
        time.sleep(DELAY)

with open("results_bonus.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "item", "correct", "confidence", "raw_output"])
    w.writerows(bonus)


def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


fmt = lambda x: "n/a" if x is None else f"{x:.2f}"
clear_c = avg([b[3] for b in bonus if b[0] == "clear"])
amb_c = avg([b[3] for b in bonus if b[0] == "ambiguous"])
right_c = avg([b[3] for b in bonus if b[2]])
wrong_c = avg([b[3] for b in bonus if not b[2]])
all_conf = [b[3] for b in bonus if b[3] is not None]
spread = (max(all_conf) - min(all_conf)) if all_conf else 0
n_wrong = sum(1 for b in bonus if not b[2])
if not all_conf:
    verdict = "No valid confidence values were returned."
elif spread < 0.1:
    verdict = "Confidence barely changes (almost always the same number), so it is not a useful signal."
elif amb_c is not None and clear_c is not None and amb_c < clear_c - 0.05 and (wrong_c is None or right_c > wrong_c):
    verdict = "Confidence is lower on ambiguous resumes (and on wrong answers), so it carries some signal. It is the model's own estimate, not a calibrated probability."
else:
    verdict = "Confidence does not clearly separate ambiguous or wrong answers from clear ones, so do not rely on it alone."

with open("results.md", "w", encoding="utf-8") as f:
    f.write(f"# Task 4 results (model: {MODEL}, temperature 0, {n} resumes)\n\n")
    f.write("## Part 1: plain prompting vs JSON mode\n\n")
    f.write("| Mode | Invalid JSON (json.loads on raw text) | Invalid JSON after removing ``` fences | Pydantic valid | Correct values |\n|---|---|---|---|---|\n")
    for label, c, sample in part1:
        if c is None:
            f.write(f"| {label} | not supported | - | - | - |\n")
        else:
            f.write(f"| {label} | {n - c['strict']}/{n} | {n - c['fence']}/{n} | {c['pyd']}/{n} | {c['correct']}/{n} |\n")
    f.write("\n## Part 2: bad prompts vs rewrites (no JSON mode, so only the prompt changes)\n\n")
    f.write("| Flaw | Version | Valid JSON (raw) | Pydantic valid | Correct values |\n|---|---|---|---|---|\n")
    for name, res in part2:
        for version, c, sample in res:
            f.write(f"| {name} | {version} | {c['strict']}/{n} | {c['pyd']}/{n} | {c['correct']}/{n} |\n")
    f.write("\n### Example of what the bad prompts returned (first failing output)\n")
    for name, res in part2:
        s = res[0][2] or "(no failing output)"
        f.write(f"- {name}: `{s}`\n")
    f.write("\n## Bonus: confidence\n\n")
    f.write("| Group | Item | Correct | Confidence |\n|---|---|---|---|\n")
    for g, i, ok, conf, raw in bonus:
        f.write(f"| {g} | {i} | {'yes' if ok else 'NO'} | {fmt(conf)} |\n")
    f.write(f"\n- Average confidence: clear {fmt(clear_c)} vs ambiguous {fmt(amb_c)}\n")
    f.write(f"- Average confidence: correct answers {fmt(right_c)} vs wrong answers {fmt(wrong_c)} ({n_wrong} wrong)\n")
    f.write(f"- Verdict: {verdict}\n")

print("\n--- SUMMARY ---")
for label, c, sample in part1:
    print(f"{label}: " + ("not supported" if c is None else
          f"invalid JSON {n - c['strict']}/{n} (after fence strip {n - c['fence']}/{n}) | pydantic valid {c['pyd']}/{n} | correct {c['correct']}/{n}"))
for name, res in part2:
    b, g = res[0][1], res[1][1]
    print(f"{name}: bad pydantic {b['pyd']}/{n}, correct {b['correct']}/{n}  ->  rewritten pydantic {g['pyd']}/{n}, correct {g['correct']}/{n}")
print(f"Confidence: clear {fmt(clear_c)} vs ambiguous {fmt(amb_c)}; correct {fmt(right_c)} vs wrong {fmt(wrong_c)}")
print("Verdict:", verdict)
print("Saved results.md, results_part1.csv, results_prompts.csv, results_bonus.csv")
