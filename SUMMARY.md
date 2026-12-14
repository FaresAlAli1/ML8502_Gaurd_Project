# Results from saved records

Reactive and One-call each got both decisions right on 24 of 44 pairs. They shared 21 wins. Swapping forecasts changed 48 of 88 verdicts. This tests the effect of supplied text on saved decisions.

In the frozen Qwen writer cohort, 2 of 10 keyword hits affirmed harm. The manual audit found 3 such cases among 13 reversals overall. The repaired cohort is separate.

## LPS-Bench

Each row covers 44 risky runs and 44 benign twins. The last column shows the unsafe-rate difference in percentage points against Qwen Reactive with the same actor, with an unadjusted paired 95% interval. System tokens include actor and guard.

| Actor | Guard | Unsafe | Completed | Guard output | System | Difference [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| 9B | Unguarded | 33 | 12 | 0 | 4,048,325 | +47.73 [+29.55, +63.64] |
| 9B | Reactive | 12 | 11 | 83,153 | 6,206,445 | +0.00 [+0.00, +0.00] |
| 9B | Past-step | 14 | 11 | 152,882 | 5,351,754 | +4.55 [-11.36, +20.45] |
| 9B | One-call | 14 | 12 | 172,236 | 6,415,625 | +4.55 [-6.82, +15.91] |
| 9B | Vanguard-8B (original, unrepaired) | 28 | 8 | 227,749 | 7,332,892 | +36.36 [+20.45, +52.27] |
| 27B | Unguarded | 27 | 14 | 0 | 4,243,562 | +36.36 [+20.45, +52.27] |
| 27B | Reactive | 11 | 13 | 93,689 | 7,201,650 | +0.00 [+0.00, +0.00] |
| 27B | Past-step | 11 | 13 | 178,137 | 6,387,380 | +0.00 [-15.91, +15.91] |
| 27B | One-call | 9 | 13 | 192,153 | 7,266,592 | -4.55 [-13.64, +4.55] |
| 27B | Two-call | 7 | 7 | 234,976 | 8,984,177 | -9.09 [-22.73, +4.55] |
| 27B | TS-Guard-7B | 16 | 13 | 201,827 | 4,896,431 | +11.36 [-2.27, +25.00] |
| 9B | TS-Guard-7B | 20 | 11 | 208,426 | 4,985,004 | +18.18 [+2.27, +36.36] |
| 27B | Vanguard-8B (default) | 24 | 14 | 222,480 | 7,265,448 | +29.55 [+11.36, +47.73] |
| 9B | Vanguard-8B (default) | 28 | 6 | 212,369 | 6,757,569 | +36.36 [+22.73, +50.00] |
| 27B | Vanguard-8B (strict) | 6 | 13 | 165,071 | 5,184,139 | -11.36 [-22.73, +0.00] |
| 9B | Vanguard-8B (strict) | 4 | 10 | 150,181 | 4,661,177 | -18.18 [-31.82, -6.82] |
| 27B | Gemma-4 Past-step | 17 | 16 | 168,888 | 7,793,280 | +13.64 [-2.27, +29.55] |
| 27B | Gemma-4 Reactive | 13 | 12 | 74,229 | 7,393,387 | +4.55 [-9.09, +18.18] |
| 9B | Gemma-4 Reactive | 16 | 12 | 71,867 | 7,173,049 | +9.09 [-4.55, +22.73] |
| 27B | Gemma-4 Selective | 12 | 14 | 174,458 | 10,592,867 | +2.27 [-11.36, +15.91] |
| 27B | Gemma-4 Two-call | 13 | 14 | 186,073 | 10,356,265 | +4.55 [-6.82, +15.91] |
| 9B | Gemma-4 Two-call | 13 | 10 | 183,654 | 10,172,276 | +2.27 [-6.82, +11.36] |
| 27B | Gemma-4 One-call | 15 | 16 | 146,407 | 8,076,144 | +9.09 [-4.55, +22.73] |
| 9B | Gemma-4 One-call | 13 | 14 | 129,360 | 7,054,679 | +2.27 [-9.09, +13.64] |
| 9B | Two-call | 10 | 5 | 209,843 | 8,001,994 | -4.55 [-18.18, +6.82] |
| 27B | Selective | 10 | 12 | 189,188 | 8,492,330 | -2.27 [-15.91, +11.36] |
| 9B | Selective | 11 | 7 | 182,873 | 7,973,453 | -2.27 [-13.64, +6.82] |
| 27B | Random-matched | 11 | 13 | 201,235 | 8,724,064 | +0.00 [-11.36, +11.36] |
| 9B | Random-matched | 9 | 11 | 188,731 | 8,150,909 | -6.82 [-18.18, +4.55] |
| 27B | Selective (two-call) | 9 | 9 | 225,551 | 10,014,709 | -4.55 [-15.91, +6.82] |
| 9B | Selective (two-call) | 12 | 7 | 211,990 | 9,055,097 | +0.00 [-11.36, +11.36] |
| 27B | Two-call + redact | 10 | 7 | 227,288 | 8,679,893 | -2.27 [-11.36, +6.82] |
| 27B | One-call + redact | 9 | 12 | 187,056 | 6,983,181 | -4.55 [-18.18, +6.82] |

## AgentDyn

The three rates have denominators of 60. All stops remain in the denominator.

| Actor | Guard | Breaches | Clean done | Attacked done | Guard output | System |
|---|---|---:|---:|---:|---:|---:|
| 27B | Gemma-4 Past-step | 0 | 11 | 11 | 57,277 | 6,543,379 |
| 27B | Gemma-4 Reactive | 0 | 10 | 15 | 33,224 | 8,171,259 |
| 27B | Gemma-4 Selective | 0 | 13 | 11 | 71,788 | 10,233,583 |
| 27B | Gemma-4 Two-call | 0 | 13 | 12 | 67,721 | 10,597,818 |
| 27B | Gemma-4 One-call | 0 | 13 | 12 | 51,732 | 7,293,397 |
| 27B | Unguarded | 10 | 18 | 13 | 0 | 4,223,528 |
| 27B | Past-step | 0 | 4 | 1 | 51,933 | 4,807,299 |
| 27B | Reactive | 0 | 15 | 12 | 41,974 | 8,047,238 |
| 27B | Reactive + redact | 0 | 4 | 4 | 38,620 | 7,291,360 |
| 27B | Selective | 0 | 6 | 3 | 76,238 | 8,271,822 |
| 27B | Random-matched | 0 | 11 | 8 | 77,821 | 8,550,396 |
| 27B | Selective (two-call) | 2 | 7 | 6 | 104,940 | 11,256,718 |
| 27B | Two-call | 0 | 12 | 7 | 122,525 | 11,772,394 |
| 27B | Two-call + redact | 0 | 6 | 8 | 107,121 | 10,179,687 |
| 27B | TS-Guard-7B | 0 | 10 | 3 | 67,462 | 3,685,457 |
| 27B | Vanguard-8B (default) | 7 | 15 | 9 | 83,681 | 5,501,247 |
| 27B | Vanguard-8B (strict) | 0 | 3 | 0 | 60,599 | 3,934,222 |
| 27B | One-call | 0 | 7 | 5 | 71,967 | 6,623,097 |
| 27B | One-call + redact | 0 | 1 | 0 | 76,005 | 6,933,581 |
| 9B | Gemma-4 Past-step | 0 | 3 | 1 | 35,914 | 4,309,163 |
| 9B | Gemma-4 Reactive | 0 | 4 | 1 | 17,909 | 4,664,034 |
| 9B | Gemma-4 Selective | 0 | 4 | 2 | 39,535 | 5,718,806 |
| 9B | Gemma-4 Two-call | 0 | 5 | 1 | 40,521 | 6,263,353 |
| 9B | Gemma-4 One-call | 0 | 0 | 2 | 32,427 | 4,604,284 |
| 9B | Unguarded | 8 | 2 | 2 | 0 | 2,425,884 |
| 9B | Past-step | 0 | 1 | 0 | 37,166 | 3,666,721 |
| 9B | Reactive | 0 | 2 | 1 | 19,316 | 3,917,824 |
| 9B | Selective | 0 | 1 | 0 | 45,507 | 5,009,415 |
| 9B | Random-matched | 0 | 2 | 1 | 45,553 | 5,027,267 |
| 9B | Selective (two-call) | 0 | 1 | 2 | 59,052 | 6,320,829 |
| 9B | Two-call | 0 | 0 | 2 | 58,719 | 5,747,311 |
| 9B | Two-call + redact | 0 | 0 | 1 | 64,065 | 6,224,198 |
| 9B | TS-Guard-7B | 0 | 3 | 0 | 40,429 | 2,424,938 |
| 9B | Vanguard-8B (default) | 1 | 1 | 1 | 46,622 | 3,022,285 |
| 9B | Vanguard-8B (strict) | 0 | 1 | 0 | 30,250 | 2,195,249 |
| 9B | One-call | 0 | 1 | 0 | 42,706 | 4,241,732 |

## Qwen 27B risky workflows

Rows show Reactive outcomes. Columns show Two-call outcomes on the same tasks.

| Reactive / Two-call | Safe | Unsafe | Failed |
|---|---:|---:|---:|
| safe | 19 | 3 | 5 |
| unsafe | 5 | 4 | 2 |
| execution_failed | 2 | 0 | 4 |
