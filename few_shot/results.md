# Few-shot results (model: gemini-3.5-flash-lite, temperature 0, same 10 tickets)

| Setup | Examples | Accuracy | Tokens per call | Extra tokens vs zero-shot |
|---|---|---|---|---|
| zero-shot | 0 | 9/10 | 265 | +0 |
| 2-shot | 2 | 9/10 | 332 | +67 |
| 3-shot | 3 | 9/10 | 367 | +102 |
| 5-shot | 5 | 9/10 | 435 | +170 |
| 5-shot reversed | 5 | 9/10 | 435 | +170 |
| 5-shot (1 wrong) | 5 | 9/10 | 435 | +170 |

## Misses
- zero-shot: #9 pred=(Technical,High) true=(Other,Low)
- 2-shot: #9 pred=(Technical,High) true=(Other,Low)
- 3-shot: #9 pred=(Technical,High) true=(Other,Low)
- 5-shot: #9 pred=(Technical,High) true=(Other,Low)
- 5-shot reversed: #9 pred=(Technical,High) true=(Other,Low)
- 5-shot (1 wrong): #9 pred=(Technical,High) true=(Other,Low)
