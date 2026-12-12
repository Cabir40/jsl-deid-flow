import unittest

from steps.alab_conll import tagged_tokens


class SlashTokensTest(unittest.TestCase):
    def tokens(self, text, spans=(), **options):
        return [(m.group(), tag) for m, tag, _ in tagged_tokens(text, spans, **options)]

    def test_date(self):
        self.assertEqual(self.tokens("On 2/22/17, she", [(3, 10, "DATE")]),
                         [("On", "O"), ("2/22/17", "B-DATE"), (",", "O"), ("she", "O")])

    def test_spacing(self):
        text = "A/B 10/9/17. A / B Taxol/ Carbo /abc a//b"
        self.assertEqual([w for w, _ in self.tokens(text)],
                         ["A/B", "10/9/17", ".", "A", "/", "B", "Taxol", "/", "Carbo", "/", "abc", "a", "/", "/", "b"])

    def test_annotation_boundaries(self):
        self.assertEqual(self.tokens("A/B", [(0, 1, "NAME"), (2, 3, "NAME")]),
                         [("A", "B-NAME"), ("/", "O"), ("B", "B-NAME")])

    def test_split_mode(self):
        self.assertEqual(self.tokens("2/22/17", [(0, 7, "DATE")], slash_mode="split"),
                         [("2", "B-DATE"), ("/", "I-DATE"), ("22", "I-DATE"), ("/", "I-DATE"), ("17", "I-DATE")])
