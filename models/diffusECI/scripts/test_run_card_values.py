"""Kiểm tra CLI trích run card trên evidence thật và thư mục tạm."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict
import unittest


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVIDENCE = REPO / "runs/evidence/diffusECI_fold1_lr5e-5"
SCRIPT = HERE / "run_card_values.py"


def write(root: Path, name: str, contents: str) -> None:
    """Tạo một file fixture và giữ nguyên ký tự CR nếu có."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(contents)


class RunCardValuesTest(unittest.TestCase):
    def cli(self, root: Path, *args: str) -> subprocess.CompletedProcess:
        """Gọi script từ gốc repo với cùng Python đang chạy test."""
        return subprocess.run([sys.executable, "-X", "utf8", str(SCRIPT), str(root), *args],
                              cwd=str(REPO), capture_output=True, encoding="utf-8")

    def values(self, root: Path, *args: str) -> Dict[str, Any]:
        """Đọc kết quả JSON và kiểm tra mã thoát."""
        result = self.cli(root, "--json", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_evidence(self) -> None:
        values = self.values(EVIDENCE)
        self.assertEqual(values["repo_commit"], {
            "value": "d11699fe53020edbc160da5ebd74f11b3ca2ca32", "source": "run_meta.txt:6"})
        self.assertEqual(values["hardware.gpu"]["value"], "Tesla T4 15360 MiB")
        self.assertIsNone(values["hardware.ram_gb"]["value"])
        self.assertEqual(values["peak_ram_used_gb"]["value"], 10.2)
        self.assertEqual(values["peak_vram_gb"], {"value": 8.5, "source": "gpu_mem_s2.csv:8"})
        self.assertEqual(values["time.train_min"]["value"], 47.0)
        self.assertIsNone(values["time.infer_min"]["value"])
        self.assertEqual(values["checkpoint.best_epoch"]["value"], 0)
        self.assertEqual(values["results.dev_f1_best_repo_metric"]["value"], 0.0028)
        for scope in ("all", "intra", "inter"):
            self.assertEqual(values[f"results.test_p_r_f1_{scope}"]["value"], [0.0, 0.0, 0.0])
        self.assertTrue(all(entry["source"] for entry in values.values()))

        plain = self.cli(EVIDENCE)
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertIn("results.test_p_r_f1_all: [0.0000, 0.0000, 0.0000]    # nguồn:", plain.stdout)
        self.assertIn("time.infer_min: null    # không tìm thấy:", plain.stdout)

    def test_two_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "run_meta.txt", "=== session 1 ===\ndata: manifest1.0_fold2\nn_fold: 1\n"
                  "cuda_visible_devices: 1\n=== session 2 ===\ncuda_visible_devices: 1\n")
            write(root, "gpu_mem_s1.csv", "timestamp, index, memory.used [MiB]\n"
                  "2026/11/23 05:00:00.123, 1, 2048\n2026/11/23 05:02:00.123, 0, 12000\n"
                  "2026/11/23 05:02:00.123, 1, 4096\n")
            write(root, "gpu_mem_s2.csv", "timestamp, index, memory.used [GiB]\n"
                  "2026/11/23 12:00:00.123, 1, 3\n2026/11/23 12:03:30.123, 1, 6.26\n")
            write(root, "ram_mem_s2.csv", "time, used MiB, total MiB\n12:00:00, 4000, 16384\n")
            write(root, "train_noprogress.txt", "Epoch 1 dev F1: 0.9\n")
            write(root, "train.log", "Epoch 0: hp_metric=0.12500\rEpoch 1: hp_metric/f1_val=0.23456\r\n"
                  "Epoch 2: hp_metric=0.23455\nF1: 0.9\n")
            write(root, "predictions/pairs_test.jsonl.summary.json", '{"fold": 2, "infer_min": 1.26}')
            values = self.values(root)
            self.assertEqual(values["peak_vram_gb"], {"value": 6.3, "source": "gpu_mem_s2.csv:3"})
            self.assertEqual(values["time.train_min"]["value"], 5.5)
            for filename in ("gpu_mem_s1.csv", "gpu_mem_s2.csv"):
                self.assertIn(filename + ":timestamp", values["time.train_min"]["source"])
            self.assertEqual(values["hardware.ram_gb"]["value"], 16.0)
            self.assertEqual(values["checkpoint.best_epoch"], {"value": 1, "source": "train.log:1"})
            self.assertEqual(values["results.dev_f1_best_repo_metric"]["value"], 0.2346)
            self.assertEqual(values["time.infer_min"]["value"], 1.3)
            self.assertIn("fold2.eval.json", values["results.test_p_r_f1_all"]["source"])

    def test_eval_priority_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preferred = "predictions/diffusECI/fold3.eval.json"
            write(root, preferred, '{"micro": {"all": {"p": 22.123456, "r": 30.5, "f1": 25.64}}}')
            write(root, "fold3.eval.json", '{"micro": {"all": {"p": 11, "r": 11, "f1": 11}}}')
            field = "results.test_p_r_f1_all"
            values = self.values(root)
            self.assertEqual(values[field]["value"], [22.1235, 30.5, 25.64])
            self.assertTrue(values[field]["source"].startswith(preferred + ":"))
            values = self.values(root, "--fold", "3", "--eval", str(root / "fold3.eval.json"))
            self.assertEqual(values[field]["value"], [11, 11, 11])

    def test_train_and_predict_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "train.log", "=== session 1 ===\n2026-11-23 05:00:00,000 Epoch 0\n"
                  "2026-11-23 05:03:00,000 dev F1: 0.24242\n=== session 2 ===\n"
                  "2026-11-23 12:00:00,000 Epoch 1\n2026-11-23 12:05:00,000 dev F1: 0.34567\n")
            write(root, "predict.log", "inference took 135 seconds\n")
            write(root, "gpu_mem_s1.csv", "timestamp,index,memory.used [MiB]\n"
                  "2026/11/23 05:00:00,0,2048\n2026/11/23 05:00:00,1,3072\n")
            values = self.values(root, "--fold", "1")
            self.assertEqual(values["time.train_min"]["value"], 8.0)
            self.assertIn("train.log:5-6", values["time.train_min"]["source"])
            self.assertEqual(values["checkpoint.best_epoch"]["value"], 1)
            self.assertEqual(values["time.infer_min"]["value"], 2.2)
            self.assertEqual(values["peak_vram_gb"]["value"], 3.0)
            self.assertIn("chưa xác định GPU", values["peak_vram_gb"]["source"])

    def test_best_result_breaks_rounded_tie(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "train.log", "Best result is updated to (0.33, 0.45, 0.3836589698046181)\n"
                  "\rEpoch 8: 100%| 2814/2814 [21:42<00:00, hp_metric/f1_val=0.384]\n"
                  "\rEpoch 12: 100%| 2814/2814 [21:42<00:00, hp_metric/f1_val=0.352]\n"
                  "Best result is updated to (0.32, 0.46, 0.3838028169014085)\n"
                  "\rEpoch 17: 100%| 2814/2814 [21:15<00:00, hp_metric/f1_val=0.384]\n")
            values = self.values(root, "--fold", "1")
            self.assertEqual(values["checkpoint.best_epoch"], {"value": 17, "source": "train.log:4"})
            self.assertEqual(values["results.dev_f1_best_repo_metric"]["value"], 0.3838)

    def test_missing_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            values = self.values(root, "--fold", "2")
            for scope in ("all", "intra", "inter"):
                entry = values[f"results.test_p_r_f1_{scope}"]
                self.assertIsNone(entry["value"])
                self.assertIn("fold2.eval.json", entry["source"])
            unresolved = self.cli(root, "--json")
            self.assertEqual(unresolved.returncode, 0)
            self.assertIn("không xác định được fold", unresolved.stderr)
            missing = self.cli(root / "missing")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("thư mục run không tồn tại", missing.stderr)


if __name__ == "__main__":
    unittest.main()
