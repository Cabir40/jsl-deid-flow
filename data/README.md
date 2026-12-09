# data/

Data files, one folder per kind. The app writes its outputs here, imports land here, and files you copy in by hand are
listed on **Data & models** without an import. Nothing here is committed except these READMEs: **never commit patient
data**.

| Folder | What goes in | Made by |
|---|---|---|
| `notes/` | notes files: `<name>.csv` or `<name>.parquet` with a `text` column (other columns are kept) | you |
| `conll/` | CoNLL files: `<name>.conll` (gold, silver, or cleaned) | **Code filter**, a label map, or you |
| `preannotation/` | pipeline predictions: `<name>.parquet` folders (`text`, `ner_chunk`, `masked`, …) | **Prediction**, or copied in |
