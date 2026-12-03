# Task 2: Few-shot prompting

Model: gemini-3.5-flash-lite, temperature 0, same 10 tickets as Task 1.
Base prompt = prompts/base.txt. Only the EXAMPLES section changes.
Examples are edge cases (vague, multi-issue, sarcasm, praise + request,
security) and none of them are in the test tickets.

## Submission table
| Examples | Accuracy | Tokens per call |
|---|---|---|
| 0 | 9/10 | 265 |
| 2 | 9/10 | 332 |
| 3 | 9/10 | 367 |
| 5 | 9/10 | 435 |

Extra runs:
- 5-shot reversed order: 9/10 (435 tokens)
- 5-shot with 1 wrong label: 9/10 (435 tokens)
- Bonus, dynamic top-3 by embedding similarity: 9/10 (368 tokens)

## Order and wrong example
- Reversing the order of the 5 examples changed nothing (9/10 both).
- I flipped the multi-issue example to Technical/Low. Ticket #8 (multi-issue)
  was still Billing/High, so one wrong example did not fool this model.
  The clear rules in the prompt were stronger than one bad example.

## Best number of examples
Accuracy stayed at 9/10 for every setup, and every setup missed the same
ticket (#9, "It's not working."). So more examples only added cost:
2-shot +25% tokens, 3-shot +38%, 5-shot +64% versus zero-shot, with no gain.
Zero-shot is the cheapest option. If few-shot is needed to lock in
edge-case behaviour, 2 examples is the best choice (smallest cost for the
same accuracy). Dynamic top-3 (368 tokens) cost about the same as static
3-shot (367) and gave the same accuracy, so it did not help on this small set.

## Limitation
The vague example (Other/Low) did not fix #9. The model's prior ("not
working" means Technical) was stronger than one example. With a strong model
and only 10 tickets, accuracy hits a ceiling, so the setups are hard to
separate. A harder ticket set or a weaker model would show bigger differences.

## When few-shot is better than zero-shot
1. When label rules are company specific (what counts as High priority).
2. When tickets are ambiguous (vague, sarcastic, multi-issue).
3. When the output format must be exact.
4. When the model is weak. If zero-shot is already near 100%, extra examples
   only add token cost.