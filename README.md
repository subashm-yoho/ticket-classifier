Zero-shot ticket classifier
Prompts: prompts/v1.txt (full), v2.txt (no output format), v3.txt (no constraints).
Only the system prompt changes between versions. Same tickets, same labels, temperature 0.

Run
pip install google-genai
export GEMINI_API_KEY=...
python run_zero_shot.py

Commit
git checkout -b feature/zero-shot-prompts
git add prompts/ tickets.py run_zero_shot.py results.csv results.md README.md
git commit -m "Add versioned system prompts and zero-shot classifier"

## Results (model: gemini-3.5-flash-lite, temperature 0)
v1 (full prompt): 9/10 | v2 (no output format): 8/10 | v3 (no constraints): _/10
Strict JSON accuracy: v1 9/10 | v2 0/10 | v3 9/10

## How answers changed
- v1: Clean JSON every time. Only miss was ticket #9 ("It's not working."),
  predicted Technical/High, my label was Other/Low (vague ticket, model assumed).
- v2 (output format removed): Model answered in free text, not JSON.
  Accuracy dropped slightly (8/10) with lenient parsing, but 0/10 with strict
  parsing, so the output is unusable in a pipeline.
- v3 (constraints removed): Accuracy and JSON format stayed the same. The
  output format already kept the answer short; constraints matter more for
  edge cases (multi-issue tickets, extra explanations).

## Takeaway
Output format has the biggest impact on usability. Constraints matter less on
clear tickets with a strong model. Vague tickets are the weak spot in zero-shot.

