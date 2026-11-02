Table: TABLE 5. Behavior of the open-weight LLMs across the three prompt tasks. Label mass is the median probability on the label tokens (C1, polarity prompt); prompt κ is the mean Cohen's κ between the polarity labels of the three prompt wordings (3,000 reviews). Rule: decision-rule mismatch from the polarity prompt; judge: direct contradiction judgment; both rates and their κ refer to the 1–2 and 4–5 star reviews among 4,000 sampled C1 reviews. AWARE F1 refers to review-level contradictions in which the polarity of the annotated sentences opposes the rating; the next column gives the share of 1–2 star AWARE reviews judged contradictory when their sentences are mostly negative (cons., consistent) or mostly positive (contr., contradictory). Complaint shares refer to 3,000 sampled 4–5 star reviews per corpus; P and R are precision and recall against AWARE 4–5 star reviews with at least one negative sentence.

| LLM | Label mass | Prompt κ | Rule / judge, C1 (%) | κ judge–rule | AWARE F1 rule / judge | Judge, 1–2 star cons. / contr. (%) | Complaint 4–5 star, C1 / C2 (%) | Complaint P / R, AWARE |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Qwen3-8B | 1.000 | 0.88 | 9.1 / 24.2 | −0.09 | 0.50 / 0.11 | 22.9 / 13.5 | 30.9 / 30.8 | 0.57 / 0.95 |
| Mistral-7B | 1.000 | 0.81 | 6.2 / 70.6 | 0.05 | 0.48 / 0.48 | 100.0 / 100.0 | 21.2 / 21.8 | 0.60 / 0.90 |
| Phi-4-mini | 1.000 | 0.90 | 6.4 / 43.3 | 0.07 | 0.45 / 0.40 | 99.1 / 95.2 | 20.4 / 20.6 | 0.64 / 0.84 |
| OLMo-2-1B | 0.976 | 0.54 | 40.6 / 62.3 | 0.02 | 0.49 / 0.29 | 24.7 / 23.9 | 89.2 / 91.8 | 0.42 / 0.77 |
