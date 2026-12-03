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

