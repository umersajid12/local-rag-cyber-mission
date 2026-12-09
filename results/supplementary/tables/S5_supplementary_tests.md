| condition | comparison | metric | difference | ci95 low | ci95 high | paired cells | exact p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | graph_rag_vs_vector_rag | end-to-end path F1 | 0.796 | 0.764 | 0.828 |  |  |
| clean | graph_rag_vs_iterative_vector_rag | end-to-end path F1 | 0.833 | 0.8 | 0.864 |  |  |
| clean | iterative_vector_rag_vs_vector_rag | end-to-end path F1 | -0.037 | -0.055 | -0.019 |  |  |
| clean | graph_only_vs_graph_rag | exact ordered path (exploratory McNemar) | 0.307 |  |  | {'a_only': 46, 'b_only': 0, 'both': 104, 'neither': 0} | 2.84e-14 |
| distractor | graph_rag_vs_vector_rag | end-to-end path F1 | 0.826 | 0.794 | 0.856 |  |  |
| distractor | graph_rag_vs_iterative_vector_rag | end-to-end path F1 | 0.857 | 0.826 | 0.888 |  |  |
| distractor | iterative_vector_rag_vs_vector_rag | end-to-end path F1 | -0.032 | -0.047 | -0.016 |  |  |
| distractor | graph_only_vs_graph_rag | exact ordered path (exploratory McNemar) | 0.307 |  |  | {'a_only': 46, 'b_only': 0, 'both': 104, 'neither': 0} | 2.84e-14 |
