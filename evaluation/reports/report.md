# DocuNest-AI Evaluation Report

| question                                           |   context_precision |   context_recall |   faithfulness |   answer_relevancy |   citation_correctness |   latency_seconds |   chunk_size |   top_k |   hallucination_rate |   hit_rate@k |   mrr |
|:---------------------------------------------------|--------------------:|-----------------:|---------------:|-------------------:|-----------------------:|------------------:|-------------:|--------:|---------------------:|-------------:|------:|
| What is the main purpose of the uploaded document? |                   1 |                1 |              0 |                  0 |                      1 |          8.62e-07 |          800 |       4 |                    1 |          0.5 |   0.5 |
| What is the color of the moon in this document?    |                   0 |                0 |              0 |                  0 |                      1 |          8.81e-07 |          800 |       4 |                    1 |          0.5 |   0.5 |

## Summary
- Retrieval hit-rate@k: 0.500
- Mean reciprocal rank: 0.500
- Unsupported-answer rate: 1.000