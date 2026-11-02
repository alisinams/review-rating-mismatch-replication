Table: TABLE 4. Agreement with human labels. AWARE: 10,195 polar sentences; contradiction metrics use sentences from 1–2 and 4–5 star reviews (human prevalence 35.2%). CT: 10,977 polar test reviews, technical-issue reviews counted as negative; TPR, FPR, and Youden J = TPR − FPR refer to the negative decision; ECE uses 15 bins.

| Instrument | AWARE macro-F1 | AWARE neutral (%) | Contr. P | Contr. R | Contr. bias (pp) | CT macro-F1 | CT TPR | CT FPR | CT J | CT ECE |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| VADER | 0.59 | 29.1 | 0.57 | 0.38 | −11.7 | 0.64 | 0.40 | 0.03 | 0.36 | 0.19 |
| TextBlob | 0.54 | 35.4 | 0.49 | 0.33 | −11.5 | 0.58 | 0.29 | 0.02 | 0.27 | 0.20 |
| TW-RoBERTa | 0.75 | 35.3 | 0.83 | 0.44 | −16.8 | 0.86 | 0.77 | 0.05 | 0.72 | 0.15 |
| RoBERTa-3class | 0.75 | 44.0 | 0.82 | 0.40 | −18.1 | 0.86 | 0.79 | 0.06 | 0.73 | 0.13 |
| SiEBERT | 0.78 | 0.0 | 0.72 | 0.66 | −2.7 | 0.91 | 0.90 | 0.08 | 0.82 | 0.09 |
| DistilBERT-SST2 | 0.71 | 0.0 | 0.59 | 0.68 | +5.7 | 0.90 | 0.93 | 0.14 | 0.80 | 0.09 |
| mBERT-5star | 0.74 | 13.4 | 0.70 | 0.54 | −7.6 | 0.89 | 0.85 | 0.06 | 0.79 | 0.11 |
| DeBERTa-AWARE | 0.82 | 0.9 | 0.77 | 0.72 | −2.5 | 0.92 | 0.91 | 0.07 | 0.84 | 0.06 |
| DeBERTa-rating | 0.76 | 2.1 | 0.73 | 0.57 | −7.9 | 0.92 | 0.89 | 0.04 | 0.84 | 0.08 |
| Qwen3-8B | 0.80 | 26.4 | 0.80 | 0.52 | −12.3 | 0.92 | 0.92 | 0.08 | 0.84 | 0.07 |
| Mistral-7B | 0.77 | 45.1 | 0.85 | 0.37 | −19.6 | 0.91 | 0.88 | 0.05 | 0.83 | 0.08 |
| Phi-4-mini | 0.79 | 30.3 | 0.84 | 0.48 | −14.9 | 0.91 | 0.87 | 0.05 | 0.82 | 0.08 |
| OLMo-2-1B | 0.38 | 0.0 | 0.39 | 0.66 | +25.2 | 0.70 | 0.99 | 0.56 | 0.43 | 0.25 |
