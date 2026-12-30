# Frozen query composition (Table 3)

This directory evaluates **retrieval Top-1** and **complete assignment Exact** from one model's frozen primitive predictions. It includes the original scoring and assignment functions, the ordered-pair construction, the cross-state stress test, and a portable JSON Lines input adapter. The adapter replaces the original dataset and checkpoint loaders.

## Run the synthetic checks

From this directory, use Python 3.11–3.13 with NumPy and SciPy. The checks were run with NumPy 2.1.3 and SciPy 1.15.3.

```sh
python -m unittest discover -v
python -c "import json; from test_pairs import synthetic_row; print(json.dumps(synthetic_row()))" > toy.jsonl
python evaluate_composition.py toy.jsonl
python evaluate_composition.py toy.jsonl --factors MC
python evaluate_composition.py toy.jsonl --study stress
```

The toy generator uses idealized probabilities for one artificial source. The default run yields 24 tasks, Top-1 and Exact of 1.0, and no assignment ties. Dropping R produces an assignment tie in every task. These checks exercise the protocol only. The toy scores do not estimate model performance.

## Evaluate your predictions

Run `python evaluate_composition.py predictions.jsonl --study pairs --k 8 --factors MCR`. Supply one JSON object per line and one file per model and seed. Each line represents one complete source. Use the synthetic generator above to inspect the schema.

| Field | Required content |
| --- | --- |
| `clips` | 12 records, one per combination of two mechanisms, three processing states and two upstream token sequences. Each record has nonempty string fields `sample_id`, `source_key`, `speaker_id`, `M`, `C`, `parent_id`. |
| `m_classes`, `c_classes` | Ordered lists of the two mechanism and three processing labels in the frozen readouts' actual column order. |
| `p_M`, `p_C` | 12 × 2 and 12 × 3 probability matrices in clip order. Each row sums to one. |
| `p_R` | 12 × 12 matrix in the same order. Entry i,j is the frozen probability that clips i and j share an upstream token sequence. |

Use stable, opaque identifiers. Within a source, `parent_id` must encode verified upstream identity. This ground truth defines the query design and expected answers. The scorer reads only the requested labels and frozen predictions. In real evaluations, obtain those predictions independently of the evaluation labels. Preserve the original identifiers for exact replay because the deterministic panel selection and tie ordering depend on their hashes.

## Protocol and scope

- **Pairs** is the default and matches the two composition columns of Table 3. Each candidate contains two recordings of one source with the same processing state and different mechanisms. M and C refer to the first endpoint. R refers to the pair. The design fixes one left parent per source by hash, then enumerates 12 target combinations and two alternative processing states.
- **Stress** uses one reference recording from a third processing state. This tests cross-state use of R. The supported pair study followed this stress test. Report the two designs separately.
- Each score sums log probabilities for the requested factors. A zero probability gives a score of negative infinity. Retrieval selects one candidate. Complete assignment maximizes the total score under a one-to-one matching. Exact requires all assignments to be correct. The main metrics use the chosen answers, with tie rates and unique-optimum metrics reported separately.
- The default pool has eight candidates. `--k 4` uses the target plus one change per factor. `--factors` accepts `MCR`, `MC`, `MR`, `CR`, or `R`. Each run averages 24 tasks per source, then weights sources equally.

The paper's same-semantics comparison used 300 held-out sources and ten paired training runs. To reproduce its point estimates, evaluate every frozen model separately and average the per-model means within each cohort. Keep the separate three-seed cohort independent. This directory ships no evaluation records or model predictions. It does not train models, fit readouts, estimate confidence intervals, or evaluate the public-task AUROC columns.
