# Five-domain benchmark recovery

The historical candidate comes from `d7d4232`. Its seed is 42 and its calibration fraction is 0.25. The source changes include `c5d1c6c` for HotpotQA evidence, `b8df285` for authored tasks, `c09be38` for dataset pins and `266e131` for HumanEval instructions. The recovery used a new output path. The original local file contained six records and stayed intact.

| Domain | Source | Evaluation | Calibration |
| --- | --- | ---: | ---: |
| Code generation | MBPP sanitized test | 8 | 2 |
| Code generation | HumanEval test | 7 | 3 |
| Quantitative analysis | GSM8K main test | 15 | 5 |
| Research QA | HotpotQA distractor validation | 15 | 5 |
| Support triage | Authored | 15 | 5 |
| Content generation | Authored | 15 | 5 |
| Total | | 75 | 25 |

The independent rebuild read the four pinned Parquet files directly and used the historical ingestion code in a separate directory. The result matched all 100 IDs, source references, domains, splits, statement hashes and specification hashes. The manifest also matched the full JSONL and configuration digests. There were zero deviations from the historical candidate.

| Dataset | Source rows | SHA-256 of pinned Parquet | License |
| --- | ---: | --- | --- |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/4bb6404fdc6cacfda99d4ac4205087b89d32030c/README.md) | 257 | `e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850` | CC BY 4.0 |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/blob/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/README.md) | 164 | `2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6` | MIT |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) | 1,319 | `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` | MIT |
| [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/README.md) | 7,405 | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` | CC BY-SA 4.0 |

The dataset cards identify the licenses. Keep the MIT notices with redistributed material. Credit MBPP and HotpotQA, link their licenses and identify adaptations. Preserve share-alike terms for adapted HotpotQA material. The repository contains the authored YAML, source metadata and hashes. Rebuild the external records locally.

## Checks and findings

All statements and references were nonempty and unique after Unicode, case and whitespace normalization. Each external record matched its native source. All 20 HotpotQA prompts contained the ten source paragraphs in order, with valid supporting titles and sentence references. All 20 GSM8K targets matched the final numeric answer. The code prompts retained their original stubs or first example tests. The source programs and tests parsed as Python without execution. The authored cases contained instructions, context and reference checklists. A scan for common instruction overrides found none.

The historical loader strips the initial indentation of six HumanEval completions. Concatenation with the original stub fails for `humaneval_9`, `humaneval_21`, `humaneval_36`, `humaneval_78`, `humaneval_82` and `humaneval_139`. The source completions parse correctly. Both authored files still carry draft notices. Resolve these findings before freezing the population.

## Rebuild

Use a fresh destination for every rebuild. An existing destination preserves prior split assignments. Run the commands from the repository root with the pinned environment.

```powershell
uv run --frozen python -m oasis.bench.ingest --all --output data/recovered-tasks.jsonl
uv run --frozen python -m oasis.bench.manifest verify --tasks data/recovered-tasks.jsonl
```

The optional download tests use temporary files. The standard suite uses local fixtures.
