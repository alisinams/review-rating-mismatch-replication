Table: TABLE 2. Sentiment instruments. Throughput was measured on one RTX 3090 shared with other workloads, on the C1 sample for lexicons (one CPU core) and encoders and on the CT reviews for LLMs. The in-house models were scored inside cross-fitting, so no separate throughput is reported.

| Instrument | Family | Backbone, parameters | Training signal | Output | Precision | Reviews/s |
|:--|:--|:--|:--|:--|:--|--:|
| VADER | Lexicon | rule-based lexicon | social media lexicon | compound score | n/a | 12500 |
| TextBlob | Lexicon | Pattern lexicon | adjective lexicon | polarity score | n/a | 5882 |
| TW-RoBERTa | Encoder | RoBERTa-base, 125M | tweets (TweetEval) | 3 classes | fp16 | 1786 |
| RoBERTa-3class | Encoder | RoBERTa-large, 355M | labeled social media posts | 3 classes | fp16 | 253 |
| SiEBERT | Encoder | RoBERTa-large, 355M | 15 sentiment datasets | 2 classes | fp16 | 320 |
| DistilBERT-SST2 | Encoder | DistilBERT, 66M | SST-2 movie reviews | 2 classes | fp16 | 2609 |
| mBERT-5star | Encoder | mBERT-base, 167M | product reviews, 6 languages | 1–5 stars | fp16 | 3947 |
| DeBERTa-AWARE | In-house | DeBERTa-v3-base, 184M | AWARE human labels | 3 classes | bf16 | n/a |
| DeBERTa-rating | In-house | DeBERTa-v3-base, 184M | C1 star ratings | 1–5 stars | bf16 | n/a |
| Qwen3-8B | LLM | Qwen3-8B, 8.2B | zero-shot | 3 labels | 4-bit NF4 | 33 |
| Mistral-7B | LLM | Mistral-7B-Instruct-v0.3, 7.2B | zero-shot | 3 labels | 4-bit NF4 | 36 |
| Phi-4-mini | LLM | Phi-4-mini-instruct, 3.8B | zero-shot | 3 labels | 4-bit NF4 | 20 |
| OLMo-2-1B | LLM | OLMo-2-1B-Instruct, 1.5B | zero-shot | 3 labels | bf16 | 160 |
