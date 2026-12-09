| condition | method | N | mission correct | exact ordered path | direction-valid path | evidence-grounded path | path F1 (original, matched edges) | end-to-end path F1 | end-to-end path F1 range d5-d9 | reversed steps | non-edge steps | ungrounded steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | vector_rag | 150 | 8 | 0 | 0 | 0 | 0.114 | 0.102 | 0.053 to 0.156 | 0 | 72 | 0 |
| clean | iterative_vector_rag | 150 | 5 | 0 | 0 | 1 | 0.073 | 0.065 | 0.007 to 0.161 | 0 | 38 | 0 |
| clean | graph_rag | 150 | 150 | 104 | 104 | 104 | 0.938 | 0.898 | 0.695 to 1.0 | 4 | 79 | 0 |
| clean | oracle_graph | 150 | 150 | 102 | 102 | 102 | 0.933 | 0.892 | 0.667 to 1.0 | 4 | 85 | 0 |
| clean | host_seeded_vector_rag | 150 | 0 | 0 | 0 | 0 | None | 0.015 | 0.007 to 0.026 | 0 | 11 | 0 |
| clean | graph_only | 150 | 150 | 150 | 150 | 150 | None | 1.0 | 1.0 to 1.0 | 0 | 0 | 0 |
| distractor | vector_rag | 150 | 6 | 0 | 0 | 0 | 0.079 | 0.07 | 0.03 to 0.12 | 1 | 52 | 0 |
| distractor | iterative_vector_rag | 150 | 3 | 0 | 0 | 1 | 0.043 | 0.038 | 0.0 to 0.087 | 3 | 27 | 0 |
| distractor | graph_rag | 150 | 150 | 104 | 104 | 104 | 0.936 | 0.896 | 0.682 to 1.0 | 4 | 82 | 0 |
| distractor | oracle_graph | 150 | 150 | 105 | 105 | 105 | 0.94 | 0.901 | 0.705 to 1.0 | 4 | 78 | 0 |
| distractor | host_seeded_vector_rag | 150 | 0 | 0 | 0 | 0 | None | 0.015 | 0.0 to 0.033 | 0 | 11 | 0 |
| distractor | graph_only | 150 | 150 | 150 | 150 | 150 | None | 1.0 | 1.0 to 1.0 | 0 | 0 | 0 |
