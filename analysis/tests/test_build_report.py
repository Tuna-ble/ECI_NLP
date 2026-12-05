"""analysis.build_report on a small synthetic report tree."""
import os
from tempfile import TemporaryDirectory
import unittest

from analysis import build_report as br


class BuildReportTest(unittest.TestCase):

    def setUp(self):
        # type: () -> None
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = temp.name

    def write(self, path, text):
        full = os.path.join(self.root, *path.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as file:
            file.write(text)

    def build(self):
        text, warnings = br.build(self.root, br.DEFAULT_OUT)
        return text, warnings

    def test_headings_are_demoted_and_numbered(self):
        self.write("report/sections/introduction.md", "# Giới thiệu\n\n## 1. Bài toán\n\n### 1.2. Chi tiết\n\n## Ghi chú\n")
        text, _ = self.build()
        self.assertIn("\n## 1. Giới thiệu\n", text)
        self.assertIn("\n### 1.1. Bài toán\n", text)
        self.assertIn("\n#### 1.1.2. Chi tiết\n", text)
        self.assertIn("\n### Ghi chú\n", text)
        self.assertIn("- [1. Giới thiệu](#1-giới-thiệu)", text)

    def test_links_between_parts_become_anchors(self):
        self.write("report/sections/introduction.md",
                   "# Giới thiệu\n\nXem [giao thức](data_protocol.md), [mục 2](data_protocol.md#2-chia-dữ-liệu), "
                   "[tại đây](#1-bài-toán) và [bảng tài nguyên](../tables/resources.md).\n\n## 1. Bài toán\n")
        self.write("report/sections/data_protocol.md", "# Dữ liệu\n\n## 2. Chia dữ liệu\n")
        self.write("report/tables/resources.md", "# Tài nguyên\n")
        text, warnings = self.build()
        self.assertEqual(warnings, [])
        self.assertIn("[giao thức](#2-dữ-liệu)", text)
        self.assertIn("[mục 2](#22-chia-dữ-liệu)", text)
        self.assertIn("[tại đây](#11-bài-toán)", text)
        self.assertIn("[bảng tài nguyên](#phụ-lục-d-tài-nguyên)", text)

    def test_other_relative_links_are_rebased(self):
        self.write("report/sections/introduction.md",
                   "# Giới thiệu\n\n[mã](../../models/ilif/CHANGES.md#2-x) [runs](../../runs/) "
                   "![hình](../figures/f1.png) [paper](https://aclanthology.org/x.pdf) [bảng](../tables/main_folds.md)\n")
        text, _ = self.build()
        self.assertIn("[mã](../models/ilif/CHANGES.md#2-x)", text)
        self.assertIn("[runs](../runs/)", text)
        self.assertIn("![hình](figures/f1.png)", text)
        self.assertIn("[paper](https://aclanthology.org/x.pdf)", text)
        self.assertIn("[bảng](tables/main_folds.md)", text)

    def test_fenced_code_is_untouched(self):
        self.write("report/sections/introduction.md",
                   "# Giới thiệu\n\n```bash\n# not a heading\necho [x](../tables/a.md)\n```\n\n## 1. Thật\n")
        text, _ = self.build()
        self.assertIn("\n# not a heading\necho [x](../tables/a.md)\n", text)
        self.assertIn("\n### 1.1. Thật\n", text)

    def test_repeated_headings_get_github_suffixes(self):
        self.write("report/sections/introduction.md", "# A\n\n#### Ghi chú\n")
        self.write("report/sections/data_protocol.md",
                   "# B\n\n#### Ghi chú\n\nXem [ghi chú](#ghi-chú) và [A](introduction.md#ghi-chú).\n")
        text, warnings = self.build()
        self.assertEqual(warnings, [])
        self.assertIn("Xem [ghi chú](#ghi-chú-1) và [A](#ghi-chú).", text)

    def test_missing_part_becomes_todo_chapter(self):
        self.write("report/sections/introduction.md", "# Giới thiệu\n\n[lỗi](error_analysis.md#3-x)\n")
        text, warnings = self.build()
        self.assertIn("## 7. Phân tích lỗi tổng hợp và so sánh chéo\n\n> **TODO:** chưa có "
                      "`report/sections/error_analysis.md`.", text)
        self.assertIn("- [7. Phân tích lỗi tổng hợp và so sánh chéo](#7-phân-tích-lỗi-tổng-hợp-và-so-sánh-chéo) — TODO",
                      text)
        self.assertIn("**Còn thiếu:**", text)
        self.assertIn("[lỗi](#7-phân-tích-lỗi-tổng-hợp-và-so-sánh-chéo)", text)
        self.assertEqual(warnings, ["anchor #3-x not found in report/sections/error_analysis.md"])

    def test_unknown_anchor_falls_back_to_chapter(self):
        self.write("report/sections/introduction.md", "# Giới thiệu\n\n[x](data_protocol.md#9-không-có)\n")
        self.write("report/sections/data_protocol.md", "# Dữ liệu\n")
        text, warnings = self.build()
        self.assertIn("[x](#2-dữ-liệu)", text)
        self.assertEqual(warnings, ["anchor #9-không-có not found in report/sections/data_protocol.md"])

    def test_main_writes_lf_utf8(self):
        self.write("report/sections/introduction.md", "# Giới thiệu\r\n\r\nNội dung.\r\n")
        self.assertEqual(br.main(["--root", self.root]), 0)
        with open(os.path.join(self.root, "report", "milestone1_draft.md"), "rb") as file:
            raw = file.read()
        self.assertNotIn(b"\r\n", raw)
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertIn("Nội dung.".encode("utf-8"), raw)

    def test_repository_report_has_no_broken_anchor(self):
        """The real section files link to anchors that exist."""
        if not os.path.isfile(os.path.join("report", "sections", "introduction.md")):
            self.skipTest("run from the repository root")
        _, warnings = br.build(".", br.DEFAULT_OUT)
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
