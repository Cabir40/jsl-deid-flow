# bert/

ModernBERT PHI NER models (token classification), one Hugging Face folder each: `config.json`, `model.safetensors`,
`tokenizer.json`, `tokenizer_config.json`. The folder name is the model's name in the app.

- **Train ModernBERT** saves here: `models/bert/<save as>/model/` plus its training log and evaluation report.
- A model copied in by hand: `models/bert/<name>/config.json` (and the other files) directly in the folder.
- Use it as the NER stage of **Build Pipeline**, or as the base of the next training. A plain base model (e.g.
  `almanach/ModernBERT-bio-base`, see `downloads.yaml`) can only be a training base.
