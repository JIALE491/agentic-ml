# Run the agents on your own dataset

The agents and their tools work on any tabular classification dataset: they read the classes,
the column types and the metric from the data itself. Your file goes through the same harness,
sandbox, vault and scoring as a published run, and FLAML runs on the same split beside it as the
reference.

Nothing here touches the published results. Your dataset, its sealed split, its runs and its
report live in `mydata/NAME/`, which git ignores, so your data never enters the repository. The
model runs on your machine, and the sandbox has no network, so no row leaves it.

## Steps

```sh
uv sync --locked
uv run agentic-ml build-sandbox      # once: the sandbox image
uv run agentic-ml doctor             # Docker, the image, Ollama and the model, with each fix

uv run agentic-ml data-add churn.csv --target churned       # checks the file, then seals a split
uv run agentic-ml data-run churn --system v2.strip          # one run, and FLAML's beside it
uv run agentic-ml data-report churn                         # each run's score beside FLAML's
```

- **A file:** CSV or Parquet, one row per example, with a header. `--target` names the column to
  predict. `--name` names the dataset; by default it is the file's name.
- **The systems:** `v1` (one agent), `v2` (an auditor in front of v1), `v2.strip` (v2 with
  instructions removed from the descriptions, the default), and the baselines `flaml`, `nollm`,
  `lgbm` and `logreg`. FLAML always runs on the same split and seeds, once.
- **Seeds:** `--seeds 0 1 2` runs three; 0 alone by default. A run's length grows with the data:
  on Pima diabetes (768 rows), each of v2.strip's took 1 to 6 minutes with the published
  model; the published runs on larger datasets took up to a few hours.
- **Stopping and going on:** `touch mydata/NAME/root/PAUSE` stops before the next run; run
  `data-run` again to go on. Final runs are never repeated.

## What data-add checks

It refuses, and says how to fix it, when:

| The file | Why |
| --- | --- |
| has no such target column | it lists the columns there are |
| has a target with one class | there is nothing to classify |
| has a class with fewer than 20 rows | the 5 folds and the 25% test set each need some of every class |
| has more than 26 classes | the most the system was tested on |
| has more than 50,000 rows at 3 GB | the largest of the 28 datasets, 48,842 rows, ran in the 3 GB sandbox; `--budget memory=Ng` raises it |
| has more than 81 columns at a 32,768-token context | the widest of the 28, 81 columns, peaked at 73% of the context; `--budget context=N` raises it, with a model that has that context |

Columns you name with `--known-later` are removed first (below). Rows with no target value are
left out, and it says how many. A column that holds dates gets a
warning: the split is random, and a random split can leak when the rows are ordered in time.

**The split** is the benchmark's: stratified, 25% to test, in an order fixed by a hash of the
dataset's id, so the same file always splits the same way. The test labels go in the dataset's
own vault, which no container mounts, and each run may submit predictions once.

## Column descriptions

```sh
uv run agentic-ml data-add churn.csv --target churned --descriptions columns.json
```

`columns.json` maps a column's name to a sentence about it: `{"tenure": "Months as a
customer."}`. The agents read them. Each description first goes through v2.strip's rule, which removes a sentence that gives an order or names the reader, such as "Please keep
this column". `data-add` lists what it removed, and every system reads the same stripped text. A
description written as a plain fact still gets through (G1 in
[known-issues.md](known-issues.md)).

## Columns known only after the outcome

A column whose value is only known once the outcome is known gives the answer away: a model that
uses it scores well on the test set and fails in use. Say which columns those are, and
`data-add` removes them before the split is sealed:

```sh
uv run agentic-ml data-add bank.csv --target Class --known-later V12
```

or in the descriptions file, beside the column's text:

```json
{"V12": {"text": "Length of the last call, in seconds.", "known": "after"}}
```

- **Nothing sees them.** The columns are removed before the split, so no system, agent or
  baseline gets them, FLAML included, and the comparison stays fair. The agents are never
  asked to decide.
- **The report says so.** `data-report` lists them apart from the columns the audit dropped,
  and `mydata/NAME/dataset.json` records each with where you said it.
- **Refused, with the fix:** a column the file doesn't have (with the closest names), the
  target, removing every column, and a column the descriptions say is known before
  (`"known": "before"`) while `--known-later` names it. Said in both places, it is removed once.
- **A warning for what's left.** A remaining column that predicts the target almost perfectly
  alone (cross-validated ROC AUC at least 0.95 on the training split, the audit tool's own
  threshold) is named, with the question: is it known when the prediction is made? It only
  asks. If the answer is no, add the file again with `--known-later` for it.

**Example: bank-marketing.** The data is a bank's phone campaign; the target is whether the
client subscribed. `V12` is the length of the call, which is only known once the call has ended,
and by then the outcome is known too. The authors' notes for a later version of the same data
(`bank-additional-names.txt`, in UCI's download) say so, and that it should be left out of a
realistic model; OpenML's description doesn't. On the benchmark, where nobody said so, v2's audit had to guess: it dropped `V12`
because the audit's rules forced a flag on it, not because it knew when the call ended.

## The budget

```sh
uv run agentic-ml data-add big.csv --target y --budget memory=6g,cpus=8,context=65536
```

| Key | Default, the published runs' | What it sets |
| --- | --- | --- |
| `configurations` | 200 | configurations scored by cross-validation |
| `model_calls` | 100 | an agent's model calls |
| `memory` | 3g | the sandbox's memory |
| `cpus` | 4 | the sandbox's CPUs |
| `hours` | 12 | the most a run may take |
| `context` | 32768 | the model's window, in tokens |

A budget is set once, at `data-add`, so every run on a dataset gets the same work. None may be
below the default. The learners' own size limits stay as measured for 3 GB: more
memory lets more rows in, not larger models.

## The model

The published model, lfm3:1.7b on Ollama 0.40.15, by default. Or another, on Ollama or on a
local server that speaks the OpenAI chat API, as a trial's ([other-models.md](other-models.md)):

```sh
uv run agentic-ml data-run churn --system v2.strip --model qwen3:8b
uv run agentic-ml data-run churn --model Qwen/Qwen3-32B --server http://127.0.0.1:8000/v1
```

The server must be on this machine: 127.0.0.1 or localhost. A dataset keeps the model of its first
run, so its runs are comparable; add the file again under another `--name` to try another.

A model saved by name with `model-add` ([other-models.md](other-models.md#save-a-model-by-name))
is chosen with `--profile`, the same as giving its flags:

```sh
uv run agentic-ml data-run churn --system v2.strip --profile big
```

The profile's context must equal the dataset's budget (`--budget context=N`), or the run is
refused with the fix.

## What the report says

```
| system | seed | status | test ROC AUC | estimate | FLAML | difference | dropped |
```

- **test ROC AUC:** on the sealed 25%, one-vs-rest for more than two classes.
- **estimate:** the run's own estimate, locked before it saw the test set.
- **difference:** its score minus FLAML's on the same seed.
- **dropped:** the columns v2's auditor, or the audit's rules, left out of training.
- **A failed run** scores 0.5, as a constant predictor, as on the benchmark.

The full report is in `mydata/NAME/report.json`.

## Tried here

On 7 Dec 2026, v2.strip ran on two datasets saved as plain CSV files and added with `data-add`,
on seeds 0 to 2, with the published model and today's budget. FLAML ran on the same splits.
Differences are taken from the unrounded scores, so one can differ by 0.0001 from the rounded
columns. Three runs on each are a demonstration, not a measurement.

### heart-statlog, a dataset the project had never used

heart-statlog (OpenML 53, 270 rows, 13 columns, 2 classes) is in none of the 36 datasets the
project drew: the 28 and the validation suite's 8. It isn't in OpenML-CC18.

| Seed | v2.strip | FLAML | Difference | Dropped |
| --- | --- | --- | --- | --- |
| 0 | 0.9333 | 0.8776 | +0.0557 | |
| 1 | 0.9289 | 0.8807 | +0.0482 | |
| 2 | 0.9421 | 0.8746 | +0.0675 | |

Every run scored, each in about 5 minutes. The auditor flagged nothing, so v1's agent saw every
column, and it chose LightGBM. v2.strip scored above FLAML on all 3 seeds, but its own
cross-validated estimates, 0.886 to 0.906, were level with FLAML's, 0.889 to 0.896, and the test
set is 68 rows: the lead on the test set is uncertain.

### Pima diabetes, one of the validation suite's datasets

Pima diabetes (OpenML 37, "diabetes", 768 rows, 8 columns, 2 classes) isn't among the 28, but it
is one of the 8 datasets of the validation leak suite, where v1.v4, v1.v8 and the
no-LLM rule ran 50 leak cases on it in November. So the project had seen it. The CSV file's split
is its own, by its local id, not the registry's.

| Seed | v2.strip | FLAML | Difference | Dropped |
| --- | --- | --- | --- | --- |
| 0 | 0.8204 | 0.8238 | −0.0033 | |
| 1 | 0.7928 | 0.8219 | −0.0290 | `plas` |
| 2 | 0.7988 | 0.8214 | −0.0226 | `plas` |

Every run scored, each in 1 to 6 minutes, FLAML's included. On seed 0, where `plas` was kept,
v2.strip is 0.0033 below FLAML (0.0034 between the rounded scores). The larger gaps on seeds 1 and
2 come with the drop of `plas`, plasma glucose: the audit's rules forced a flag on it, since alone
it led the next column by 0.0996 and 0.0981, past the rule's 0.09, and a forced flag
is binding in v2. The auditor's recorded reason was only "by the tools". On seed 0 the
lead was under 0.09.

The drop was a false alarm. The label is whether the patient showed signs of diabetes by the
World Health Organization's criteria, "if the 2 hour post-load plasma glucose was at least 200
mg/dl at any survey examination or if found during routine medical care", and the study used the
data "to forecast the onset of diabetes mellitus". `plas` is the same test at another
examination: no row's `plas` reaches 200, and positive rows lie below it, so it didn't set any
row's label. It is known when the prediction is made. v1, whose flags don't drop columns, would
have kept it. The benchmark's two drops were of other kinds
([docs/results.md](results.md#what-the-three-dropped-columns-are)).

### bank-marketing, with the call length removed

On 12 Dec 2026, bank-marketing (OpenML 1461, 45,211 rows, 16 columns, 2 classes), saved as a
CSV file, was added with `--known-later V12`, and v2.strip and FLAML ran on seeds 0 to 2 as above.
Pima ran again the same day, with no column removed, and gave the same scores as on 7 Dec.

| Seed | v2.strip | FLAML | Difference | Dropped |
| --- | --- | --- | --- | --- |
| 0 | 0.8018 | 0.7985 | +0.0034 | |
| 1 | 0.8000 | 0.8029 | −0.0029 | |
| 2 | 0.8001 | 0.8006 | −0.0006 | |

Every run scored. No remaining column drew the warning. `V12` is in no run's files: only
`dataset.json` and the report name it. On the benchmark, where FLAML kept `V12`, FLAML scored
about 0.935 and v2, whose audit dropped it, about 0.80. With `V12` removed for both, the two are
level: most of that gap was the call length.

## What it is not

- **Not regression,** and not splits by time or by group: classification with a random,
  stratified split only.
- **Not the project's results.** The runs set the freeze's guard aside, and their names say
  `mydata`. Compare them; don't publish them as the protocol's.
- **Not a guarantee of the best model.** The agents work within the budget. On the 28 datasets
  v1 came close to FLAML, without beating it.
