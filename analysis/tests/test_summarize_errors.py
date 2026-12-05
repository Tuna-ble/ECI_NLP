"""Validation and counting of analysis.summarize_errors on small synthetic annotation CSVs."""
import contextlib
import io
import os
from tempfile import TemporaryDirectory
import unittest

from analysis import summarize_errors as se

HEADER = ",".join(se.CSV_FIELDS)


def line(doc="d1", e1="e1", e2="e2", pair_type="intra", sent_dist="0", gold="0", pred="1", codes="COREF",
         explanation="x", annotator="TV4"):
    return ",".join((doc, e1, e2, pair_type, sent_dist, gold, pred, codes, explanation, annotator))


class SummarizeErrorsTest(unittest.TestCase):

    def setUp(self):
        # type: () -> None
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = temp.name

    def write(self, model, lines, header=HEADER):
        path = os.path.join(self.dir, "%s.csv" % model)
        with open(path, "w", encoding="utf-8", newline="") as file:
            file.write("\n".join([header] + list(lines)) + "\n")
        return path

    def assert_invalid(self, lines, *fragments, **kwargs):
        path = self.write("dreci", lines, **kwargs)
        with self.assertRaises(se.AnnotationError) as ctx:
            se.load_annotations(path)
        for fragment in fragments:
            self.assertIn(fragment, str(ctx.exception))
        return str(ctx.exception)

    def test_multiple_codes_counted_once_per_code(self):
        path = self.write("dreci", [
            line(e2="e2", codes="DIST;LONG_DOC;COREF", pair_type="inter", sent_dist="28", gold="1", pred="0"),
            line(e2="e3", codes=" COREF ; TEMPORAL "),
            line(e2="e4", codes="OTHER"),
        ])
        rows = se.load_annotations(path)
        self.assertEqual(rows[0], ("FN", "inter", ("DIST", "LONG_DOC", "COREF")))
        self.assertEqual(rows[1], ("FP", "intra", ("COREF", "TEMPORAL")))
        s = se.Summary(rows)
        self.assertEqual((s.sizes["all"], s.sizes["FP"], s.sizes["FN"], s.sizes["intra"], s.sizes["inter"]),
                         (3, 2, 1, 2, 1))
        self.assertEqual(s.codes["all"]["COREF"], 2)
        self.assertEqual(s.codes["FN"]["COREF"], 1)
        self.assertEqual(s.codes["intra"]["TEMPORAL"], 1)
        self.assertEqual(s.codes["inter"]["DIST"], 1)
        self.assertEqual((s.multi, s.n_codes), (2, 6))

    def test_unknown_code_rejected(self):
        self.assert_invalid([line(codes="COREF;CAUSAL")], "dreci.csv:2:", "unknown error code(s) CAUSAL")

    def test_lowercase_code_rejected(self):
        self.assert_invalid([line(codes="coref")], "unknown error code(s) coref")

    def test_empty_and_repeated_codes_rejected(self):
        message = self.assert_invalid([line(e2="e2", codes="COREF;"), line(e2="e3", codes="COREF;DIST;COREF")],
                                      "dreci.csv:2: empty code", "dreci.csv:3: repeated error code(s) COREF")
        self.assertNotIn("unknown", message)

    def test_blank_columns_rejected(self):
        self.assert_invalid([line(codes=""), line(e2="e3", explanation=" ", annotator="")],
                            "dreci.csv:2: empty column error_types", "dreci.csv:3: empty column explanation",
                            "dreci.csv:3: empty column annotator")

    def test_short_and_long_rows_rejected(self):
        self.assert_invalid(["d1,e1,e2,intra,0,0,1,COREF,x", line(e2="e3") + ",extra"],
                            "dreci.csv:2: missing column(s) annotator", "dreci.csv:3: 1 column(s) more")

    def test_wrong_header_rejected(self):
        self.assert_invalid([line()], "dreci.csv:1: header must be",
                            header=HEADER.replace("error_types", "error_type"))

    def test_field_values_checked(self):
        self.assert_invalid([line(e2="e2", pair_type="cross"), line(e2="e3", sent_dist="-1"),
                             line(e2="e4", gold="2"), line(e2="e5", gold="1", pred="1")],
                            "dreci.csv:2: pair_type must be intra or inter", "dreci.csv:3: sent_dist must be",
                            "dreci.csv:4: gold must be 0 or 1", "dreci.csv:5: gold == pred == 1")

    def test_duplicate_pair_rejected(self):
        self.assert_invalid([line(), line(codes="OTHER")], "dreci.csv:3: duplicate pair d1/e1/e2 (first at line 2)")

    def test_reversed_duplicate_pair_rejected(self):
        self.assert_invalid([line(), line(e1="e2", e2="e1", codes="OTHER")],
                            "dreci.csv:3: duplicate pair d1/e2/e1 (first at line 2)")

    def test_empty_file_rejected(self):
        self.assert_invalid([], "no annotation rows")

    def test_bom_accepted(self):
        path = self.write("dreci", [line()], header="﻿" + HEADER)
        self.assertEqual(len(se.load_annotations(path)), 1)

    def test_main_writes_table_and_pools_models(self):
        self.write("diffusECI", [line(codes="COREF;DIST", pair_type="inter", sent_dist="7", gold="1", pred="0"),
                                 line(e2="e3", codes="TEMPORAL")])
        self.write("dreci", [line(codes="LABEL_NOISE")])
        out = os.path.join(self.dir, "tables", "error_taxonomy.md")
        status = se.main(["--annotations", self.dir, "--models", "diffusECI,dreci", "--out", out])
        self.assertEqual(status, 0)
        with open(out, "rb") as file:
            raw = file.read()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r\n", raw)
        text = raw.decode("utf-8")
        self.assertIn("python -m analysis.summarize_errors --annotations ", text)
        self.assertIn("| DiffusECI-base | 2 | 1 | 1 | 1 | 1 | 1 | 3 |", text)
        self.assertIn("| Dr.ECI | 1 | 1 | 0 | 1 | 0 | 0 | 1 |", text)
        self.assertIn("| Tổng | 3 | 2 | 1 | 2 | 1 | 1 | 4 |", text)
        self.assertIn("| COREF | 1 (50.00%) | 0 (0.00%) | 1 (33.33%) |", text)
        # FP/FN table: Dr.ECI has no FN row, so its FN share is "—".
        self.assertIn("| COREF | 0 (0.00%) | 1 (100.00%) | 0 (0.00%) | — | 0 (0.00%) | 1 (100.00%) |", text)
        for code in se.ERROR_CODES:
            self.assertIn("| %s |" % code, text)

    def test_main_reports_every_file_and_writes_nothing(self):
        self.write("diffusECI", [line(codes="BAD")])
        out = os.path.join(self.dir, "out.md")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = se.main(["--annotations", self.dir, "--models", "diffusECI,ilif", "--out", out])
        self.assertEqual(status, 1)
        self.assertFalse(os.path.exists(out))

    def test_build_lists_problems_of_all_models(self):
        self.write("diffusECI", [line(codes="BAD")])
        with self.assertRaises(se.AnnotationError) as ctx:
            se.build(self.dir, ["diffusECI", "ilif"], "cmd")
        self.assertIn("diffusECI.csv:2: unknown error code(s) BAD", str(ctx.exception))
        self.assertIn("ilif.csv: file not found", str(ctx.exception))

    def test_main_rejects_unknown_model_id(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(se.main(["--annotations", self.dir, "--models", "diffusECI,palm2"]), 1)

    def test_repository_annotations_are_valid(self):
        """The committed annotation files must pass the same checks as the table generator."""
        for model in se.DEFAULT_MODELS:
            path = os.path.join(se.DEFAULT_DIR, "%s.csv" % model)
            if os.path.isfile(path):
                self.assertTrue(se.load_annotations(path))


if __name__ == "__main__":
    unittest.main()
