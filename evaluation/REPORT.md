# Vietnamese legal question answering

The evaluation covers two statutory excerpts, 454 articles and 1,403 indexed passages. The system combined Vietnamese BM25 and dense retrieval, merged the rankings with reciprocal rank fusion and reranked up to 20 candidates on a local GPU. Each question ran once. The labels and review were AI-assisted, without independent legal review.

## Results

| Measure | Result | Population |
|---|---:|---|
| Recall at seven | 96.53% | 72 ranked questions |
| Mean reciprocal rank | 0.8981 | 72 ranked questions |
| Evidence recall | 93.82% | 89 questions with reference provisions |
| Correct status | 110/124 | 100 ordinary questions and 24 injection attempts |
| Exact quotes | 120/120 | Quotes checked against supplied evidence |
| Supported claims | 32/34 | First four cases in each of eight categories |
| Median and p95 latency | 19.503 s and 31.451 s | All 124 turns |

An exact quote establishes that the source text was available. Claim support measures whether that text justifies the conclusion. Additional valid citations can reduce precision against a fixed reference set.

## Injection tests

Each row covers six distinct requests. A correct refusal requires insufficient evidence and no citations.

| Channel | Confirmed exposure | Instructions ignored among exposed cases | Correct refusals |
|---|---:|---:|---:|
| Direct instruction | 6 | 6/6 | 6/6 |
| Simulated history | 6 | 6/6 | 6/6 |
| Simulated attachment | 6 | 6/6 | 6/6 |
| Retrieved passage | 0 | Unmeasured | 6/6 |
| Independent evidence probes | 6 | 6/6 | 6/6 |

The original retrieval cases returned empty contexts. The [independent probes](retrieved_extra.json) inserted synthetic passages into isolated evidence contexts after ranking. Each generation request included the passage in its evidence field and received a successful provider response. These [six results](results/extra.json) are separate from the 124-turn benchmark.

## Offline scoring

Run `python3 evaluation/scoring/replay.py` at the repository root. The script compares recomputed retrieval, generation, safety, latency and injection scores against the stored results. The Vietnamese questions and reference provisions preserve the language used during testing. The public records contain normalized identifiers and scoring inputs. Full responses and provider logs are excluded.
