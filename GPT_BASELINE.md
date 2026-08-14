# GPT sequential baseline

The GPT baseline uses GPT as the pipeline-search policy. The existing
`SearchEvaluator` still fits every pipeline and computes its metrics.

## Setup

Install the OpenAI Python SDK in the environment used for the experiments:

```bash
python -m pip install openai
```

Set the API key in the shell. Do not put the key in source code or commit it:

```bash
export OPENAI_API_KEY="your-api-key"
```

## Run

The following example gives GPT 1,000 reproducibly sampled training rows and
allows it to evaluate 30 pipelines:

```bash
python -m HPO_feb.experiments.runner \
  --dataset secom \
  --method gpt \
  --budget 30 \
  --gpt-sample-rows 1000 \
  --gpt-max-input-chars 2000000 \
  --gpt-model gpt-5.6-terra \
  --gpt-reasoning-effort medium \
  --gpt-runs 1 \
  --seed 42 \
  --output-dir plots/gpt
```

For the lower-cost metadata-only baseline, use:

```bash
python -m HPO_feb.experiments.runner \
  --dataset secom \
  --method gpt \
  --budget 30 \
  --gpt-sample-rows 0 \
  --gpt-print-api \
  --gpt-model gpt-5.6-terra \
  --gpt-reasoning-effort medium \
  --gpt-runs 1 \
  --seed 42 \
  --output-dir plots/gpt_metadata
```

With `--gpt-sample-rows 0`, no individual feature rows or targets are sent.
GPT receives full-training-split metadata, legal pipeline candidates, and only
the validation feedback from pipelines it selected earlier in the same run.
`--gpt-print-api` prints every logical request and response for inspection; it
does not print `OPENAI_API_KEY`.

To send raw training rows only in the first request, use:

```bash
--gpt-sample-rows 1000 --gpt-sample-once
```

On trial 1, GPT returns `candidate_id` and a concise reusable
`dataset_insights` summary. Later requests omit raw `X` and `y` and include
only full-training metadata, that summary, legal candidates, and prior
validation feedback. Without `--gpt-sample-once`, the same sample is sent on
every trial.

Repeat `--dataset` to run multiple configured datasets. Use `--gpt-runs` for
repetitions; each run makes `budget` paid API requests.

## Information sent to GPT

Each request contains:

- metadata calculated from the training split;
- the fixed downstream model name;
- up to 1,000 approximately stratified training rows, including targets;
- all legal pipeline candidate IDs and their operator settings;
- prior candidate IDs and validation scores for the current run.

Validation rows, validation labels, test rows, test labels, and test scores are
not placed in the API request. Test metrics computed locally by the shared
evaluator are retained only in experiment outputs.

For wide datasets, 1,000 rows can exceed the model context window. The runner
uses compact columnar JSON and deterministically selects the largest sample that
fits `--gpt-max-input-chars`. It prints and records the actual row count. Set
the option to `0` to force all requested rows, but that can produce an API
`context_length_exceeded` error.

The structured GPT response contains only `{"candidate_id": N}`. The history
CSV records the candidate ID, response ID, exact requested model name,
reasoning effort, and token-usage metadata. For a publication, prefer a
versioned model snapshot when available and retain the history files and this
source revision.

History filenames include the fixed downstream model, for example:

```text
gpt_history_madelon_accuracy_lr.csv
gpt_history_madelon_accuracy_rf.csv
gpt_history_madelon_accuracy_nn.csv
```

## Budget accounting

One successful GPT selection consumes one pipeline evaluation. Invalid or
duplicate candidates are prevented with a strict JSON schema whose allowed IDs
contain only unevaluated candidates. Data inspection and API token costs should
be reported separately from pipeline evaluation cost.

The implementation intentionally does not use the UCB materialization budget:
`--budget` is the common number of pipeline evaluations for GPT and the other
search baselines.
