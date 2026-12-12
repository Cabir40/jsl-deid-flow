import unittest

import stages
from stages.training.train_bert.build import build
from vendor.finetune_phi import unit_windows


class TrainingUnitTest(unittest.TestCase):
    def test_job_parameters(self):
        inputs = {"base": [{"ref": "base", "path": "model"}],
                  "train": [{"ref": "train", "path": "train.conll", "kind": "conll"}]}
        params, _ = build({}, inputs, {}, "output", {})
        self.assertEqual(params["training_unit"], "document")
        params, _ = build({}, inputs, {"training_unit": "sentence", "threads": 12}, "output", {})
        self.assertEqual(params["training_unit"], "sentence")
        self.assertEqual(params["threads"], 12)
        with self.assertRaises(ValueError):
            build({}, inputs, {"training_unit": "invalid"}, "output", {})

    def test_config_default(self):
        cfg = {"defaults": {"train_bert": {"training_unit": "sentence"}}}
        fields = stages.public(cfg)["stages"]["train_bert"]["fields"]
        unit = next(f for f in fields if f["key"] == "training_unit")
        self.assertEqual(unit["default"], "sentence")
        self.assertEqual(unit["option_labels"]["document"], "Document windows")

    def test_sentence_boundaries(self):
        doc = [[("Hi", "O"), ("Sam", "B-NAME")], [("Bye", "O")]]
        lengths = {"Hi": 1, "Sam": 1, "Bye": 1}
        self.assertEqual(list(unit_windows(doc, lengths, 8, "sentence")),
                         [(["Hi", "Sam"], ["O", "B-NAME"]), (["Bye"], ["O"])])
        self.assertEqual(list(unit_windows(doc, lengths, 8, "document")),
                         [(["Hi", "Sam", "Bye"], ["O", "B-NAME", "O"])])

    def test_long_sentence_preserves_tail(self):
        doc = [[("Hi", "O"), ("Sam", "B-NAME"), ("Lee", "I-NAME")]]
        lengths = {"Hi": 1, "Sam": 1, "Lee": 1}
        self.assertEqual(list(unit_windows(doc, lengths, 4, "sentence")),
                         [(["Hi", "Sam"], ["O", "B-NAME"]), (["Lee"], ["B-NAME"])])
