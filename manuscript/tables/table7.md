Table: TABLE 7. Clustering benchmark on test fold B. Silhouette is computed in the MPNet space for every method; ARI stability refits k-means on bootstrap resamples of fold A.

| Corpus | Method | k | Noise (%) | Silhouette | NPMI | Diversity | ARI stability | ε² rating | Cramér's V |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| C1 | k-means / MPNet | 16 | 0.0 | 0.067 | 0.050 | 0.65 | 0.62 | 0.441 | 0.346 |
| C1 | k-means / MiniLM | 16 | 0.0 | 0.032 | 0.049 | 0.62 | 0.56 | 0.409 | 0.336 |
| C1 | k-means / E5 | 16 | 0.0 | −0.032 | 0.038 | 0.54 | 0.52 | 0.601 | 0.411 |
| C1 | k-means / BGE | 16 | 0.0 | 0.001 | 0.028 | 0.61 | 0.49 | 0.593 | 0.412 |
| C1 | k-means / TF-IDF | 16 | 0.0 | −0.101 | 0.018 | 0.45 | 0.27 | 0.248 | 0.261 |
| C1 | LDA | 16 | 0.0 | −0.014 | 0.012 | 0.78 | n/a | 0.271 | 0.275 |
| C1 | UMAP + HDBSCAN | 31 | 26.0 | 0.010 | 0.078 | 0.63 | n/a | 0.382 | 0.282 |
| C2 | k-means / MPNet | 16 | 0.0 | 0.058 | 0.052 | 0.67 | 0.51 | 0.417 | 0.342 |
| C2 | k-means / MiniLM | 16 | 0.0 | 0.062 | 0.041 | 0.65 | 0.57 | 0.349 | 0.312 |
| C2 | k-means / TF-IDF | 16 | 0.0 | −0.073 | 0.027 | 0.46 | 0.38 | 0.225 | 0.253 |
| C2 | LDA | 16 | 0.0 | −0.011 | 0.001 | 0.75 | n/a | 0.292 | 0.287 |
| C2 | UMAP + HDBSCAN | 27 | 24.9 | 0.019 | 0.068 | 0.68 | n/a | 0.338 | 0.275 |
