# Stages

Every stage type of the app is a folder here: `stages/<category>/<stage>/`. The server reads them when it starts, so a
new stage is a new folder (and a restart, or a Docker rebuild).

```
stages/
  groups.yaml                     the categories: order, names, the stages still to come
  data/split_data/                Data processing · Data splitter
    stage.yaml                    what the app shows and how it wires the stage
    build.py                      inputs + settings -> the job's params      (optional)
    run.py                        the job                                     (or reuse another stage's: step:)
    progress.py                   the job's log -> progress bar / result     (optional)
```

## stage.yaml

```yaml
label: Data splitter            # the box and palette name
title: Data splitter            # the stage page's title (default: label)
icon: "⑃"
order: 10                       # place in its category
out: conll                      # the kind of data it makes (a box to connect), or null
step: rule_based                # optional: run another stage's job (its run.py, build.py, progress.py)
uploads: [bert, conll]          # upload buttons on the stage page and in the Flow, by data kind
hidden: false                   # true: runs (old flows), but not in the sidebar / palette
inputs:                         # what can connect to it
  - {key: data, kinds: [notes, conll, preannotation], min: 1, max: 1}
  - {key: train, kinds: [conll], min: 1, max: 99, role: train}       # role: the edge's train / eval switch
fields:                         # the settings form
  - {key: test_pct, label: "test %", type: float, default: 20, help: "train is the rest"}
  - {key: seed, label: seed, type: int, default: 42, default_from: data.split.random_state}   # config.yaml value first
  - {key: mode, label: mode, type: select, options: [a, b], option_labels: {a: "A", b: "B"}, default: a}
  - {key: size, label: size, type: float, show_if: {mode: [b]}}     # shown only when mode is b
  - {key: zs, label: labels, type: textarea, show_kinds: [pretrained]}   # shown only while such an input is connected
  - {key: output, label: save as, type: text, default: my_output}    # the output's name
blurb: >
  The text at the top of the stage page.
```

Field types: `text`, `int`, `float`, `select`, `column` (a column of the input), `textarea` (`rows`), `bool`, `pipeline` (Custom Pipeline's list of
stages), `combo` (type a value, or pick one
of `options`). `option_help: {a: …}`: a help text per option of a select. `default_from` is a dotted
path into config.yaml (`threads.<name>`: the effective thread count).

Data kinds: `notes`, `conll`, `preannotation`, `pipeline`, `base_pipeline`, `pretrained`, `bert`, `ner`, `rule_based`, `guard`
(server/stages.py KINDS, web/src/stages.ts KIND_*).

## Custom Pipeline's annotators

`annotators:` in stages/pipeline/custom_pipeline/stage.yaml lists what its list of stages can hold: the columns an annotator reads, the
type of column it makes, its settings (named like its parameters). Another annotator that only needs its columns and `setX(...)`
calls is an entry there, no code.

## build.py

```python
def build(cfg, inputs, P, out, spec) -> tuple[dict, str]:
    """inputs: {input key: [artifact {kind, ref, path, ...}]}; P: the settings; out: the checked "save as" name.
    -> (the job's params, a one-line label for the job list); raise ValueError with a readable message"""

def missing(inputs, P) -> list[str]:     # optional: problems beyond the input counts
```

Without build.py the job gets the settings, `inputs: {key: [{name, kind, path}]}` and `output`.

## run.py

A script, run as `python -m stages.<category>.<stage>.run --job runs/<time>_<step>/`:

```python
from steps.common import load_job, start_spark
job, P, cfg = load_job()          # the job folder, build()'s params, config.yaml
...
print("[my_step] 120 notes -> data/conll/x.conll")    # the result line shown in the job list
```

Split it into notebook cells with `# ----` lines; the flow's notebook copies it (server/notebook.py).

## progress.py

```python
def parse(lines, params, out):    # fill out["progress"] = {done, total, pct, text}, out["result"], out["metrics"]
```

Without it the job's last `[<step>] ...` line is its result.

## Pretrained models

The stages of stages/pretrained/ set up a JSL Models Hub model (which one, labels, threshold) and make a box of kind `ner` or
`guard` whose folder holds only a meta.json; the model stays in the hub cache. A hub NER model can also be used directly as a box
of kind `pretrained` (deidflow/pretrained.py).

## The UI

The palette, sidebar, stage page and settings form come from stage.yaml. A stage with its own result view or inspector
panel (the evaluation report, training charts, the rule set editor) keeps it in web/src, keyed by the stage or its
step. Two need no UI code: a job that writes `report.csv` gets a table on its page, one that writes `example.json` (text,
masked, chunks) gets the example note.
