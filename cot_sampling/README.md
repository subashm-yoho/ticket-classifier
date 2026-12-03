Task 3: Chain-of-thought and sampling
Model: gemini-3.5-flash-lite. Script: run_cot_sampling.py. Tables are in results.md.

Run
pip install -U google-genai
$env:GEMINI_API_KEY="..."
python run_cot_sampling.py

A. Chain-of-thought (temperature 0)
(copy the two tables from results.md)

Comment: _ of 5 hard problems correct without CoT, _ of 5 with CoT. CoT used about _x more output tokens.
On the 2 easy controls both were _/2, so CoT only added tokens.

B. Temperature (5 runs of one creative prompt)
(copy the table from results.md)

0: _ (almost the same sentence every time)
0.7: _ (same idea, different wording)
1.2: _ (different ideas, odd words, sometimes less coherent)
C. top_p at temperature 1.0
(copy the table from results.md)

0.3: _ (only the most likely words are allowed, so outputs stay similar and safe)
0.95: _ (more words allowed, so more variety)
Temperature changes how flat the probabilities are; top_p cuts off the unlikely tail. Change one at a time.
Recommended settings
Task	temperature	top_p	Notes
Extraction	0	1.0 (default)	Same answer every time, strict JSON format, short max tokens, no CoT
Summarisation	0.2 to 0.3	0.9	Faithful to the source, small wording variety, no CoT
Brainstorming	0.9 to 1.2	0.95	Many different ideas; run several times and pick the best

When chain-of-thought is a waste of tokens
Simple lookups, classification and extraction (like the ticket classifier): one step, nothing to reason about.
One-step arithmetic or easy questions: same accuracy, more tokens (see easy controls).
Models that already think internally: extra "think step by step" mostly repeats work.
When the output must be strict JSON or very short, or when latency and cost matter.
Creative writing: reasoning text does not make the output better.
