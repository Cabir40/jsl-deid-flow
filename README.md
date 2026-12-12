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
  rule_based/       rule-based models: <name>/rules.yaml + the rule file and fitted model a build saves
  decision/         decision / guard models for the PHI leak check
data/
  notes/            <name>.csv or .parquet with a text column
  alab/             <name>.json exported from Annotation Lab
  conll/            <name>.conll
  preannotation/    <name>.parquet: pipeline predictions
notebooks/          notebooks made from flows (📓 Notebook), and the job folders of their runs
```

Each folder has a README saying what goes in and in which format. Anything copied into the right folder shows up on
**Data & models** (no import needed); the app writes its own results to the same folders. Only the READMEs and the
rule sets' `rules.yaml` files are in git.

## What it does

| Screen / stage | What it does |
|---|---|
| **Flow** | The flow as a graph: data, models and stages as boxes. **Monitor** shows live status, progress and logs; **✎ Edit** adds (double-click or drag from the palette), connects, moves and deletes them. **▶ Run flow** runs every stage that isn't done, in order. |
| *Data processing* · **CoNLL Generator** | Converts completed Annotation Lab JSON annotations to BIO CoNLL using the original span offsets. Upload a JSON export, choose the output name, and download the resulting CoNLL from the completed job. |
| *Data processing* · **Data splitter** | Splits notes, a CoNLL or a pre-annotation into train / test (/ dev) parts of the same kind by percentage, optionally **stratified by a column** (each value keeps its share in every part). Identical note texts always stay in one part, a CoNLL is split by note, and the same seed gives the same parts. |
| *Data processing* · **Code filter** | Label clean-up: identifier-labelled chunks that are clinical concept codes (SNOMED, CPT, ICD, LOINC, GUIDs) go back to `O`; writes a cleaned CoNLL. |
| *Data processing* · **Label filter** | Keeps or drops labels of a CoNLL or pre-annotation (the others become O); can drop notes without entities and repeated notes. |
| *Data processing* · **Label checker** | Finds label errors inside each note without a model: words labelled in one place and not in another, or with two labels. Reports them, and can label the missed ones. |
| *Data processing* · **Merge CoNLLs** | Several CoNLLs and pre-annotations into one CoNLL, repeated notes once. |
| *Pretrained models* · **Medical NER, Zero-shot NER, FlashBERT, DecisionModel** | Sets up a model of the JSL Models Hub without training: which model, the labels to find and the min confidence (zero-shot), tried on an example note. The NER ones connect to Build Pipeline, a DecisionModel to PHI leak check · PHI Guard. |
| *Rule-based models* · **Contextual parser, Regex matcher, Text matcher** | Builds a rule set (regex, contextual or phrases) into its Spark NLP annotator, saves it in `models/rule_based/<name>/` and tries it on an example note. In the Flow, connect its rule set box to Build Pipeline. |
| *Model training* · **Train ModernBERT** | Fine-tunes a ModernBERT PHI NER model on CoNLL files or pre-annotations (made a CoNLL first, as Code filter does), with a label map and an optional sample of each input (`25%`, `300` notes); loss and F1 charts. |
| *Model training* · **Train Spark NER** | Trains a Spark NLP NER model (MedicalNerApproach, clinical word embeddings) on CoNLL files or pre-annotations; per-epoch scores in the log. Its model connects to Build Pipeline. |
| *Decision models* · **PHI leak check · nano** | Cuts masked notes into overlapping windows and scores each with a local guard model; flags notes with a likely leak and shows the flagged windows. |
| *Decision models* · **PHI leak check · PHI Guard** | Scores each masked note as a whole with a small PHI Guard model: an uploaded `phi-guard-…-onnx` folder, or a pretrained DecisionModel. The same report. |
| *Pipelines* · **Build Pipeline** | A JSL pretrained de-id pipeline (or a saved one) as the base, optionally with a trained ModernBERT model as its NER stage, plus any number of **rule sets** as rule stages. Saved as a pipeline and tested on an example note. NER models can be merged in: yours (Train Spark NER) or pretrained ones of the JSL Models Hub, e.g. zero-shot models with the labels you list. |
| *Pipelines* · **Custom Pipeline** | Your own de-id pipeline, annotator by annotator, without a JSL pipeline as the base. It is a list of stages, started from the default, a copy of another one or a template (Clinical NER; the 40 stages of the JSL de-id pipeline optimized v2; `stages/pipeline/custom_pipeline/templates.yaml`; any pipeline can be saved as one of your own): insert, delete or move any of them up and down, and set its inputs, output and parameters; beside the list, the same stages as a graph, where a line drawn from box to box connects them. Stages: DocumentAssembler, sentence detector, InternalDocumentSplitter, Tokenizer, NER and rule-based models (yours, or any of the JSL Models Hub by name, e.g. `ner_deid_subentity_docwise`, `ssn_parser`), ChunkMergeModel (who wins on an overlap, blackList / whiteList / replaceDict), IOBTagger, LightDeIdentification; *other parameters* takes any further parameter of an annotator. The job page lists every annotator with its columns and settings. Its page lists all your custom pipelines (definitions in `custom_pipelines/` in the app home) with status, latest F1 and the flows that use them: new, edit, test on a text, build, duplicate, delete; tick several to build them one after another or to compare them in Prediction. **Notebook**: how to use the pipeline, how it is built (every annotator as code, with the rules of its rule-based models), and each stage's rule file and model to download; the notebooks run without the app. **⬇ Pipeline**: the saved Spark pipeline, with its ModernBERT model. |
| *Pipelines* · **Prediction** | Runs one or more pipelines over one or more datasets (notes, CoNLL files or pre-annotations), batch by batch, resumable; split all or test / train; a sample of each dataset (`25%`, `300` notes). Each dataset and pipeline pair defaults to `<data_name>_pred_<pipeline_name>`. Clear **Save as** to restore automatic naming. Mode **prediction + evaluation** also scores the predictions against a CoNLL's or pre-annotation's labels, at **token level** (the numbers of sklearn's `classification_report` over every token; switches in the report: include the label O, include the B- / I- tags; both off by default) or at **chunk level** (same label, any overlap; found and leaked chunks): a **pipelines × datasets** table, the labels × pipelines per dataset, a **classification report** (per label, PHI or not, micro / macro / weighted averages) and the **confusion matrices** of the pipelines side by side, with every miss and false positive shown in its text. **⬇ tokens.csv** holds every token with its ground-truth and predicted label. **⬇ Excel** downloads the whole report as one workbook (numbers and labels only, no note text). A label map aligns the label sets; map a label to `O` to leave it out of the scores. |
| **View data** | Any notes file, CoNLL or pre-annotation, note by note, with its labels highlighted; search and label filter. |
| **Data & models · All jobs · Config** | What is imported and made, every job with its log, the settings and credentials. |

The round: **(Rule-based models →) Build Pipeline → Prediction → Code filter → Train ModernBERT → a new model → the next
Build Pipeline**;
the PHI leak check and Prediction's evaluation mode check any step.

### ModernBERT training controls

**Save latest model** defaults to True and **Save best model** defaults to False. Enable at least one.
The selected model goes to `models/bert/<name>/model`. When both are enabled, the best model uses that path
and the latest goes to `models/bert/<name>_last/model`.

Validation runs each epoch. Selecting best keeps the winning weights in CPU memory until training ends.
Adding an eval dataset scores each selected model after training. If the same epoch wins both, one evaluation
serves both reports. Leave eval empty to skip final scoring. The job report shows times by phase.

### ModernBERT pipeline templates

In **Custom Pipeline → New pipeline**, choose `modernbert` (7 stages) or `modernbert_rule` (13 stages).
Select the ModernBERT model at stage 4 and give the pipeline a new name. Both templates produce `ner_chunk`, `masked` and `ner_label`.
The rule template uses the five bundled regex matchers plus your hospital text matcher (`hospital_text_matcher` or `hospital_text_mather`).
If that dictionary is missing, import it or select your hospital text matcher at stage 5 before building.

In **Build Pipeline**, choosing a saved pipeline with a ModernBERT converter named `ner_deid_modernbert` and a new model replaces just that converter.
Leave the extra NER and rule inputs empty to keep the existing stages.

### Generate CoNLL from Annotation Lab

Open **Data processing → CoNLL Generator**. Upload or select an export, or choose **Local path** and enter the
absolute path to a JSON file on the app server. The generator reads that file in place. **Save as** follows the input
filename by default (`result_v5.json` becomes `result_v5.conll`). To rename it, enter a name without the extension. The output appears in
`data/conll/` and can be connected to training or prediction in a Flow. The default selects the last gold annotation when
available, otherwise the last completed annotation in export order. Choose **Gold only** to require a reviewed annotation.
The converter counts and skips verified whitespace-only spans and stops on mismatched offsets or conflicting overlaps. It keeps an
entity intact across an input line break. Documents are sorted by numeric task ID, retaining their original IDs and sentence order.
**Slash tokenization** keeps `2/22/17` and `A/B` as single tokens by default. Spaces, annotation boundaries and
surrounding punctuation still separate tokens. Choose **Split at every slash** for the previous behavior,
set `defaults.conll_generator.slash_mode` to `split` in `config.yaml` for the app default, or pass `--slash-mode split` on the CLI.

Clinical POS uses Spark NLP for Healthcare's `pos_clinical` model for both middle columns. Choose **X placeholders** or
pass `--pos none` for Python-only conversion.

```bash
python -m steps.alab_conll result_v1.json deid_gold_aligned.conll --selection gold_only
```

**All jobs** lists every run. ☆ makes one a favorite (listed first, can't be deleted); ✕, or the checkboxes for several, deletes a job's log, report and working
files. What a job made (models, pipelines, datasets, predictions) always stays.

### A flow as a notebook

**📓 Notebook** on the Flow page makes a Jupyter notebook of the flow as saved, in `notebooks/` in the app home: every
stage in flow order, each with the job settings the flow starts it with (from the same server code) and the stage's
own step code (`steps/<step>.py`) copied into the cells. It saves the same pipelines, predictions and models as a flow
run. Outputs get a suffix (`_nb` by default), so they are saved next to the flow's outputs and can be compared; you
can also keep the flow's own names. The dialog shows the notebook cell by cell, offers it as `.ipynb` to download, and
**▶ Run notebook** runs it as a job in the app's Python (nbclient + ipykernel), writing each cell's output into the
notebook; with Docker, **Open in JupyterLab** opens it in JupyterLab to edit and run it cell by cell. In a notebook all
stages share one Python process and one Spark session; a flow run starts one process per stage and skips the stages
that are done.

### Renaming data and models

In **✎ Edit**, a data or model box has a **name** field: **Rename** renames its file or folder in the app home, its
library entry, the boxes that use it in every flow and the "save as" of the stage that makes it; pipelines built with
a renamed ModernBERT model are pointed at the new folder. A dialog lists all of it first. Not renamed this way:
config.yaml entries, JSL pretrained pipelines, rule sets, and a Prediction's outputs (named after its "save as").

### Rule stages

Rules next to the NER models, on three pages: **Contextual parser** (`ContextualParser`: a token regex with context words, or a
dictionary; one label), **Regex matcher** (`RegexMatcherInternal`: Java regexes over the note) and **Text matcher**
(`TextMatcherInternal`: words and phrases); the last two can have several labels per model.

Each page lists its models with their labels, build status and where they are used:

- **+ New model**: paste or type the rules as text, CSV, JSON or YAML; they are checked line by line, with a preview and a test
- **Edit**, then **Build** (fits the Spark model and tries it on an example note); **Delete**
- **Upload**: a zip of a saved Spark model is used as it is; a rule file opens in the editor
- **Test** runs the model on its own example text, which is saved with it
- **Notebook**: a notebook of the model (its rules, parameters, example text and results) that runs anywhere with a licence, alone or in a zip with
  the saved Spark model

In the Flow, connect a model's box to Build Pipeline. A pipeline keeps the rules it was built with: after an edit, build it again.

### A new licence version

The Spark NLP libraries are installed when the Docker image is built, in the version of that licence; a licence only opens its own
version. After uploading a licence of another version (Config → Credentials) click **Update libraries**: they are installed once on
the data volume (`cache/jsl_libs/`), checked with a Spark start, and stay after restarts and rebuilds.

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

JupyterLab runs next to the app in the same container, on <http://localhost:8888> (`JUPYTER_PORT` for another port,
`JUPYTER=0` to turn it off). Its kernel is the app's own Python, its files are the app home (`notebooks/`, `models/`,
`data/`), and it asks for a token, made on the first start and kept in the volume (`secrets/jupyter_token`); the
app's notebook dialog opens it with the token. Forward port 8888 as well when you use an SSH tunnel. The app itself
has no login, so anyone who can open the app can also get this token: keep both ports on this machine / your tunnel.

## Quick start without Docker

With conda, no root needed (tested on Amazon Linux 2023). `docker/requirements.txt` has the versions the app is tested with; Java 11 comes
from conda. `unzip` must be installed (bun's installer uses it).

```bash
git clone https://github.com/Cabir40/jsl-deid-flow.git && cd jsl-deid-flow      # then fill in secrets/license.json (see The licence)
conda create -y -n deidflow -c conda-forge python=3.10 openjdk=11 && conda activate deidflow
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r docker/requirements.txt nbclient ipykernel openpyxl onnxruntime
k() { python -c "import json,sys; print(json.load(open('secrets/license.json'))[sys.argv[1]])" "$1"; }
pip install "spark-nlp==$(k PUBLIC_VERSION)" "spark-nlp-jsl==$(k JSL_VERSION)" --extra-index-url "https://pypi.johnsnowlabs.com/$(k SECRET)"
curl -fsSL https://bun.sh/install | bash      # builds the web app
./run.sh --host 127.0.0.1                     # serves it on :8501; next time: conda activate deidflow && ./run.sh --host 127.0.0.1
```

To get a newer version later: **⟳ Update** in the side menu shows the new commits and pulls them (fast-forward only), rebuilds
the web app and restarts the server; not while a job runs, and not over files you changed in the checkout. In Docker:
`git pull`, then `docker compose up -d --build`.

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
models/, data/ the app home's model and data folders (READMEs only; contents stay out of git)
web/           the web app (React + Vite + React Flow); web/dist is what the server serves
docker/, Dockerfile, docker-compose.yml   the image
config.default.yaml   settings a new install starts with
downloads.yaml        one-click imports listed on Data & models
```

When the app home is elsewhere (`DEIDFLOW_HOME`, or `/data` in Docker), the same `models/` and `data/` folders are
created there on the first start.
