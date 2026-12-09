| condition | method | position in run order | N | retrieval median (s) | generation median (s) | generation Q1 (s) | generation Q3 (s) | generation mean (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | vector_rag | 1 | 150 | 0.03 | 22.0 | 18.3 | 27.9 | 23.2 |
| clean | iterative_vector_rag | 2 | 150 | 0.124 | 13.1 | 10.7 | 15.8 | 12.8 |
| clean | graph_rag | 3 | 150 | 0.0 | 27.4 | 21.9 | 32.9 | 27.6 |
| clean | oracle_graph | 4 | 150 | 0.0 | 17.6 | 14.0 | 21.8 | 17.9 |
| clean | host_seeded_vector_rag | separate run | 150 | 0.031 | 16.1 | 14.3 | 17.6 | 16.9 |
| distractor | vector_rag | 1 | 150 | 0.035 | 23.2 | 18.0 | 26.9 | 23.1 |
| distractor | iterative_vector_rag | 2 | 150 | 0.151 | 14.6 | 11.5 | 17.9 | 14.3 |
| distractor | graph_rag | 3 | 150 | 0.001 | 28.3 | 24.3 | 35.3 | 29.3 |
| distractor | oracle_graph | 4 | 150 | 0.0 | 19.2 | 15.9 | 22.7 | 19.4 |
| distractor | host_seeded_vector_rag | separate run | 150 | 0.026 | 7.0 | 2.8 | 12.8 | 7.9 |
