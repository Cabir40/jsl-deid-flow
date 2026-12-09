# pipelines/

De-id pipelines, one saved Spark NLP pipeline folder each (`metadata/` + `stages/`); the folder name is the pipeline's
name in the app.

- **Build Pipeline** saves here (`models/pipelines/<save as>`).
- Copy a pipeline built elsewhere into its own folder here. A pipeline with a ModernBERT stage remembers where its
  model was on the machine it was built on: after copying, use **Relink** on Data & models to point that stage at a
  model in `models/bert/` and at this app's `vendor/predict_phi.py`.
- Run these pipelines with a Spark DataFrame `transform()` (as the app does): `LightPipeline` skips the ModernBERT
  stage.
