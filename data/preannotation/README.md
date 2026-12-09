# preannotation/

Pipeline predictions ("pre-annotations"): `<name>.parquet` folders of batch files with `text`, `ner_chunk`, `masked`
(and the notes' own columns). **Prediction** writes here, one folder per dataset (and per test / train part); a run
stopped half way continues from its first missing batch. A parquet folder or file copied in is listed too.
