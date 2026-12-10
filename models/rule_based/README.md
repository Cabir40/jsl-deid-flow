# Rule-based models

One folder per model of the **Contextual parser**, **Regex matcher** and **Text matcher** pages (make, edit, upload, build and
delete them there):

- `rules.yaml`: the definition, the file the editor changes
- `model/`: the fitted Spark model, made by Build; in a notebook: `RegexMatcherInternalModel.load("models/rule_based/<name>/model")`,
  `ContextualParserModel` or `TextMatcherInternalModel`
- `rules.txt`, `config.json` (+ `dictionary.csv`) or `phrases.csv`: the annotator's own files

An uploaded Spark model has only `model/` and a small `rules.yaml` with `model: true`.
