# JSL DEID Flow

A web app for building and improving clinical de-identification models with
[Spark NLP for Healthcare](https://nlp.johnsnowlabs.com/): build a de-id pipeline, run it over notes, score it against
labelled data, clean the labels, train a ModernBERT PHI NER model on them, and feed the new model back into the next
pipeline. The whole round is drawn and run as a graph in the browser.

This repository holds **code only**. It ships no data, no models, no results and no licence key: you bring your own
licence, and add data and models by copying them into the [`models/`](models) and [`data/`](data) folders, or by
importing them in the app (upload, URL, S3, Hugging Face, a path on the machine, or one click from
[`downloads.yaml`](downloads.yaml)).

## Where things go

```
models/
  base_pipelines/   JSL pretrained de-id pipelines (downloaded with the licence on first use)
  pipelines/        de-id ("teacher") pipelines: made by Build Pipeline, or copied in
  bert/             ModernBERT PHI NER models (Hugging Face folders): trained by the app, or copied in
  ner/              Spark NLP NER models (for the coming Train Spark NER stage)
  rule_based/       rule sets: <name>/rules.yaml + the rule file and fitted model a build saves
    name_cues/        NAME after cue words / before credentials (built in)
    hospital_names/   HOSPITAL names (built in)
  decision/         decision / guard models for the PHI leak check
data/
  notes/            <name>.csv or .parquet with a text column
  conll/            <name>.conll
  preannotation/    <name>.parquet: pipeline predictions
```

Each folder has a README saying what goes in and in which format. Anything copied into the right folder shows up on
**Data & models** (no import needed); the app writes its own results to the same folders. Only the READMEs and the
rule sets' `rules.yaml` files are in git.

## What it does

| Screen / stage | What it does |
|---|---|
| **Flow** | The flow as a graph: data, models and stages as boxes. **Monitor** shows live status, progress and logs; **✎ Edit** adds (double-click or drag from the palette), connects, moves and deletes them. **▶ Run flow** runs every stage that isn't done, in order. |
| **1 · Rule-based model** | Builds a rule set (regex, contextual or phrases) into its Spark NLP annotator, saves it in `models/rule_based/<name>/` and tries it on an example note. In the Flow, connect its rule set box to Build Pipeline. |
| **2 · Build Pipeline** | A JSL pretrained de-id pipeline (or a saved one) as the base, optionally with a trained ModernBERT model as its NER stage, plus any number of **rule sets** as rule stages. Saved as a pipeline and tested on an example note. |
| **3 · Prediction** | Runs a pipeline over one or more datasets (notes, CoNLL files or pre-annotations), batch by batch, resumable; split all or test / train; N sample. Each dataset gets its own output. Mode **prediction + evaluation** also scores the predictions against a CoNLL's or pre-annotation's labels: found, recall, precision, F1, exact F1 and leaked chunks per label, with every miss and false positive shown in its text. A label map aligns the two label sets. |
| **4 · Code filter** | Label clean-up: identifier-labelled chunks that are clinical concept codes (SNOMED, CPT, ICD, LOINC, GUIDs) go back to `O`; writes a cleaned CoNLL. |
| **5 · PHI leak check** | Cuts masked notes into overlapping windows and scores each with a local guard model; flags notes with a likely leak and shows the flagged windows. |
| **6 · Train ModernBERT** | Fine-tunes a ModernBERT PHI NER model on CoNLL files, with a label map; loss and F1 charts. |
| **View data** | Any notes file, CoNLL or pre-annotation, note by note, with its labels highlighted; search and label filter. |
| **Data & models · All jobs · Config** | What is imported and made, every job with its log, the settings and credentials. |

The round: **(Rule-based models →) Build Pipeline → Prediction → Code filter → Train ModernBERT → a new model → the next
Build Pipeline**;
the PHI leak check and Prediction's evaluation mode check any step.

### Rule stages

Build Pipeline can add rule-based NER stages to a pipeline, placed before its rule merger like the JSL pipelines' own
parsers. In the Flow, add a **Rule-based model** stage (or a **rule set** input box) and connect its rule set box to
Build Pipeline; on the Build Pipeline page, tick the rule sets instead. A rule set is a small YAML file of one of three
types:

- **regex**: `RegexMatcherInternal`, Java regexes over the note; context words go in a lookbehind / lookahead, so they
  are not part of the chunk. Named `parts` keep long patterns readable.
- **contextual**: `ContextualParser`, a token regex with prefix / suffix context words (for one-token IDs).
- **phrases**: `TextMatcherInternal`, an exact word / phrase list.

Each rule set is a folder in [`models/rule_based/`](models/rule_based): built in are `name_cues` (NAME after "Dr",
"Read by:", "Author:", "Patient:", "Owner:" … or before "RN", "MD", "APRN") and `hospital_names` (HOSPITAL: names
ending in Hospital, Medical Center, Clinic, Labs …, or right before "Emergency Room"). Create, edit and test sets on
the Rule-based models page; the Rule-based model stage (and each Build Pipeline) saves a set's rule file and fitted
model in its folder, ready for
`RegexMatcherInternalModel.load("models/rule_based/<name>/model")` in a notebook.

## Requirements

- A **Spark NLP for Healthcare licence** (a JSON key file from John Snow Labs, e.g. via your account at
  [my.johnsnowlabs.com](https://my.johnsnowlabs.com)). It is never stored in the repo or the image; see
  [The licence](#the-licence).

## The licence

[`license.example.json`](license.example.json) shows the licence file's fields, all empty. Copy it to
`secrets/license.json` and paste your licence's values into it (or put your own licence JSON file there):

```bash
mkdir -p secrets && cp license.example.json secrets/license.json && chmod 600 secrets/license.json
# then edit secrets/license.json: SPARK_NLP_LICENSE, SECRET, JSL_VERSION, PUBLIC_VERSION, AWS_ACCESS_KEY_ID, ...
```

`secrets/` is in `.gitignore`: never paste a licence into `license.example.json` or any other tracked file. Instead of
the file you can also upload the licence JSON on the app's **Config** page. With Docker Compose, `secrets/license.json`
is the default (`JSL_LICENSE=/other/path.json docker compose up` for another file).
- Docker, **or** for a local install: Python 3.10, Java 11, and [bun](https://bun.sh) to build the web app.
- CPU is enough; 32 GB RAM is comfortable for Spark plus a ModernBERT model.

## Quick start with Docker

```bash
git clone https://github.com/Cabir40/jsl-deid-flow.git && cd jsl-deid-flow
# secrets/license.json filled in (see The licence); it installs spark-nlp-jsl at build time as a BuildKit secret
# and is copied into the app's volume, never into the image
docker compose up -d --build
```

Open <http://localhost:8501>. Compose publishes the port on this machine only; from another computer use an SSH tunnel
(`ssh -L 8501:localhost:8501 user@machine`). Everything the app keeps (config, data, models, results) lives in the
`deidflow-data` volume (`/data` in the container).

## Quick start without Docker

```bash
git clone https://github.com/Cabir40/jsl-deid-flow.git && cd jsl-deid-flow
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install spark-nlp==<version> spark-nlp-jsl==<version> --extra-index-url https://pypi.johnsnowlabs.com/<SECRET>
                                    # versions and SECRET come with your licence JSON
./run.sh --host 127.0.0.1           # builds the web app the first time (needs bun), serves it on :8501
```

Options: `PORT=8600 ./run.sh`, `BUILD=1 ./run.sh` (rebuild the web app). Set `DEIDFLOW_HOME=/some/folder` to keep the
app's data outside the repo (default: this folder: `models/`, `data/`, `runs/`, … with their contents kept out of git).

## First steps in the app

1. **Config → Credentials**: upload your licence JSON (Docker Compose copies it in for you). Add AWS keys for `s3://`
   imports and a Hugging Face token for private repos, if you need them. Stored in `secrets/`, never shown again.
2. **Data & models**:
   - Models and data copied into `models/…` and `data/…` (see [Where things go](#where-things-go)) are listed already.
     A pipeline with a ModernBERT stage that was built on another machine: **Relink** it to a model in `models/bert/`.
   - **Downloads** lists what [`downloads.yaml`](downloads.yaml) links to (e.g. the ModernBERT-bio base model): one
     click imports it.
   - **+ Add** imports anything else: notes (CSV / parquet with a `text` column), CoNLL files, pre-annotations, ModernBERT
     models, saved pipelines, a guard model, or a JSL pretrained pipeline name. From an upload (files, a folder or a
     zip), URLs (archives unpack), `s3://`, Hugging Face, or a path on the machine.
   - The JSL de-id pipelines `large_v2` and `optimized_v2` need no import: they download with the licence on first use.
3. **Flow**: the starter flow shows what is still missing; pick the inputs in ✎ Edit, Save, and run.

### Sharing models and data with other users

Put download links in [`downloads.yaml`](downloads.yaml) (a Hugging Face repo, an http(s) URL to a file or archive,
an `s3://` prefix, or a JSL pipeline name); they appear on Data & models → Downloads. Only list what may be shared:
**never a licence key, credentials or patient data** (this file is public).

## Privacy and safety

- The app has **no login**. Keep it on `localhost` (the default for Docker Compose; `./run.sh --host 127.0.0.1`
  locally) and reach it through an SSH tunnel, or put it behind your own authenticated proxy. Do not expose it to the
  internet: it shows note text.
- All processing runs on the machine: Spark, the ModernBERT models and the guard model run locally; no note text is
  sent anywhere.
- Handle real patient data only on machines and under agreements that allow it. The contents of `models/`, `data/`,
  `runs/`, `flows/` and `secrets/` never belong in git; `.gitignore` keeps them out (except the folder READMEs and the
  rule sets' `rules.yaml`).

## Notes

- Pipelines with a ModernBERT stage (an `AnnotationConverter` that runs `vendor/predict_phi.py` with the model folder)
  work through a Spark DataFrame `transform()`, as the app runs them. `LightPipeline` / `annotate` / `fullAnnotate` skip
  that stage, so only the rule-based chunks come out.
- Settings: `config.yaml` in the app home, written from [`config.default.yaml`](config.default.yaml) on the first
  start (Spark memory, threads, form defaults). The server reads it on every request.
- Every Start / Run launches a background job, `python -m steps.<step> --job runs/<time>_<step>/`, which keeps running
  when the browser closes or the server restarts; its folder holds `job.json`, `log.txt`, `resources.csv` and
  `exit_code`.

## Repository layout

```
server/        FastAPI app: API (main.py), stage types and catalog (stages.py), flows, library and credentials,
               data viewer, evaluation scoring (evalscore.py), rule sets (rules.py)
steps/         job scripts: build_pipeline, prediction, code_filter, audit, train_bert, flow_run, fetch (imports)
deidflow/      config (incl. the models/ + data/ layout), jobs, log parsing
vendor/        helper scripts: predict_phi.py (ModernBERT inference), finetune_phi.py (training),
               code_filter.py, leak_windows.py, model_worker.py
models/, data/ the app home's model and data folders (READMEs + built-in rule sets only; contents stay out of git)
web/           the web app (React + Vite + React Flow); web/dist is what the server serves
docker/, Dockerfile, docker-compose.yml   the image
config.default.yaml   settings a new install starts with
downloads.yaml        one-click imports listed on Data & models
```

When the app home is elsewhere (`DEIDFLOW_HOME`, or `/data` in Docker), the same `models/` and `data/` folders are
created there on the first start, and the built-in rule sets are copied in.
