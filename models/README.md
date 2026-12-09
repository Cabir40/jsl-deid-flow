# models/

Every model the app uses, one folder per kind. The app writes what it builds or trains here, imports land here, and
a folder you copy in by hand is listed on **Data & models** without an import. Nothing here is committed except these
READMEs and the rule sets' `rules.yaml` files.

| Folder | What goes in | Made by |
|---|---|---|
| `base_pipelines/` | JSL pretrained de-id pipelines (Spark NLP's download cache) | downloaded with your licence on first use |
| `pipelines/` | de-id ("teacher") pipelines, one Spark pipeline folder each | **Build Pipeline**, or copied in |
| `bert/` | ModernBERT PHI NER models, one Hugging Face folder each | **Train ModernBERT**, an import, or copied in |
| `ner/` | Spark NLP NER models (`MedicalNerModel` folders) | for the Train Spark NER stage (coming) |
| `rule_based/` | rule sets: `<name>/rules.yaml` + the rule file and fitted model a build saves | you (Build Pipeline page) |
| `decision/` | decision / guard models for the PHI leak check | an import, or copied in |
