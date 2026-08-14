# Claude metadata-only sequential baseline

Claude acts only as the pipeline-search policy. The shared `SearchEvaluator`
fits the configured downstream classifier and calculates validation metrics.
Claude never receives individual dataset rows or test information.

## Setup

Install the official Anthropic Python SDK:

```bash
python -m pip install anthropic
```

Create an Anthropic API key and export it in the experiment shell:

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

Do not store the key in source code or commit it.

## Run

```bash
python -m HPO_feb.experiments.runner \
  --dataset secom \
  --method claude \
  --budget 30 \
  --claude-model claude-opus-4-8 \
  --claude-max-tokens 4096 \
  --claude-sample-rows 0 \
  --claude-runs 1 \
  --seed 42 \
  --output-dir plots/claude_metadata
```

Add `--claude-print-api` to print each request and response locally. Printing
does not make another API call and never prints `ANTHROPIC_API_KEY`.

## Protocol

Each request contains:

- metadata calculated from the complete training split;
- the fixed downstream model name;
- all legal pipeline candidate IDs and operator settings;
- the optimization metric and remaining evaluation budget;
- candidate IDs and validation results produced by Claude's earlier choices in
  the same run.

In the default metadata-only mode, it does not contain individual training
rows. It never contains validation/test rows or labels, test scores, other
baselines' results, or results from another Claude run.

Set `--claude-sample-rows` to a positive value to additionally send an
approximately stratified sample of training rows and their targets:

```bash
--claude-sample-rows 1000
```

The complete training-set metadata is always sent. For wide datasets, the
runner deterministically reduces the requested row count when necessary to
stay below `--claude-max-input-chars`, then prints and records the actual count.
Keep `--claude-sample-rows 0` for the metadata-only baseline.

To send raw sample rows only in the first request, add:

```bash
--claude-sample-rows 1000 --claude-sample-once
```

On trial 1, Claude must return both its candidate choice and a concise reusable
`dataset_insights` summary. Later requests omit `X` and `y` and include only
full-training metadata, that summary, legal candidates, and prior validation
feedback. This reduces repeated sample tokens. The Claude Messages API is
stateless, so the summary explicitly carries the useful sample information
forward without resending raw rows.

Claude is forced to call `select_pipeline` exactly once. In normal mode its
entire structured output is only `{"candidate_id": N}`. The strict candidate-ID
enum contains only currently unevaluated candidates. One successful tool choice
consumes one pipeline evaluation.

History CSV files record the selected candidate, response ID, provider, exact
model ID, API usage, and local validation/test results. The test results are
written only after local evaluation and are never added to a later Claude
request.

History filenames include the fixed downstream model (`lr`, `rf`, or `nn`) so
multi-model runs do not overwrite one another.
