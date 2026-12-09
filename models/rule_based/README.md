# rule_based/

Rule-based NER models, one folder per rule set:

```
<name>/rules.yaml   the definition: label, type (regex | contextual | phrases) and its rules
<name>/rules.txt    the annotator's rule file  (config.json for contextual, phrases.csv for phrases)   } written by
<name>/model/       the fitted RegexMatcherInternal / ContextualParser / TextMatcherInternal model        } Build Pipeline
```

Create, edit and test rule sets on the **Build Pipeline** page; pick them as rule stages of a pipeline there or in the
Flow inspector. A fitted model also loads in a notebook, e.g.
`RegexMatcherInternalModel.load("models/rule_based/name_cues/model")`.

Built in: `name_cues` (NAME after "Dr", "Read by:", "Author:", "Patient:", "Owner:" … or before RN / MD / APRN) and
`hospital_names` (HOSPITAL: names ending in Hospital, Medical Center, Clinic, Labs …, or right before "Emergency
Room"). Their `rules.yaml` files are in git; the generated files are not.
