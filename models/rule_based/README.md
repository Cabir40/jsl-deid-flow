# rule_based/

Rule-based NER models, one folder per rule set:

```
<name>/rules.yaml   the definition: label, type (regex | contextual | phrases) and its rules
<name>/rules.txt    the annotator's rule file  (config.json for contextual, phrases.csv for phrases)   } written by
<name>/model/       the fitted RegexMatcherInternal / ContextualParser / TextMatcherInternal model        } Build Pipeline
```

Create, edit and test rule sets on the **Rule-based models** page. In the Flow, a **Rule-based model** stage builds a
set (its rule file and fitted model) and its rule set box connects to **Build Pipeline**, which adds the set as a rule
stage of the pipeline. A fitted model also loads in a notebook, e.g.
`RegexMatcherInternalModel.load("models/rule_based/name_cues/model")`.

Built in: `name_cues` (NAME after "Dr", "Read by:", "Author:", "Patient:", "Owner:" … or before RN / MD / APRN) and
`hospital_names` (HOSPITAL: names ending in Hospital, Medical Center, Clinic, Labs …, or right before "Emergency
Room"). Their `rules.yaml` files are in git; the generated files are not.
