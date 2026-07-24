import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import (
    delete_memory_entry, execute_tool, get_memory_entry,
    manhattan_distance, save_index, silk_retrieve,
    take_note_one, update_memory_entry,
)


class PaperMemoryTests(unittest.TestCase):
    def test_manhattan_and_dual_route(self):
        self.assertEqual(manhattan_distance("X04", "Y12", "X05", "Y14"), 3)
        config = {"context": {"max_silk_tokens": 2500}, "retrieval": {
            "manhattan_threshold": 3, "coordinate_weight": 0.7,
            "keyword_weight": 0.3}}
        query = {"x_tags": ["X04"], "y_tags": ["Y12"], "keywords": ["AGI"]}
        entry = {"id": "m1", "topic": "AGI",
                 "summary": "用户认为湿件可能通向AGI。",
                 "xy": [["X04", "Y12"]], "keywords": ["AGI"],
                 "created": "2026-01-01"}
        self.assertIn("用户认为", silk_retrieve(
            query, {"entries": [entry]}, config))
        _, matches = silk_retrieve(
            query, {"entries": [entry]}, config, return_matches=True)
        self.assertEqual([item["id"] for item in matches], ["m1"])

    @patch("core.call_model")
    def test_one_turn_note_writes_three_layers(self, model):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model.return_value = json.dumps({
                "topic": "世界模型", "x_tags": ["X04"],
                "y_tags": ["Y12"], "keywords": ["世界模型", "确定性"],
                "summary": "用户认为世界模型需要解决确定性问题。"
            }, ensure_ascii=False)
            config = {"paths": {
                "daily_logs": str(root / "daily"),
                "silk_root": str(root / "silk"),
                "index_file": str(root / "silk" / "_index.json")},
                "api_call": {"max_retries": 0}}
            result = take_note_one("问题", "回答", {}, config)
            self.assertTrue(result["success"])
            entry = result["entry"]
            self.assertTrue((root / "daily").exists())
            self.assertTrue((root / "silk" / entry["paths"][0]).exists())
            self.assertEqual(get_memory_entry(
                config["paths"]["index_file"], entry["id"])["id"], entry["id"])

    @patch("core.call_model")
    def test_note_failure_reports_prefix_separately(self, model):
        model.return_value = json.dumps({
            "topic": "世界模型", "x_tags": ["X04"],
            "y_tags": ["Y12"], "keywords": ["世界模型"],
            "summary": "世界模型需要解决确定性问题。"
        }, ensure_ascii=False)
        result = take_note_one("问题", "回答", {}, {"api_call": {}})
        self.assertFalse(result["success"])
        self.assertIn("来源前缀", result["message"])


class ToolSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        config_file = root / "config.yaml"
        config_file.write_text("", encoding="utf-8")
        self.config = {"_config_file": str(config_file), "tools": {
            "workspace": "./workspace", "readable_paths": ["./workspace"],
            "protected_files": ["core.py"]}}

    def tearDown(self):
        self.temp.cleanup()

    def test_write_cannot_escape_workspace(self):
        self.assertIn("只能在workspace", execute_tool(
            "write_file", {"path": "../escape.txt", "content": "x"},
            self.config))

    def test_write_read_search(self):
        self.assertIn("已写入", execute_tool(
            "write_file", {"path": "note.txt", "content": "丝线测试"},
            self.config))
        self.assertEqual(execute_tool(
            "read_file", {"path": "./workspace/note.txt"}, self.config), "丝线测试")
        self.assertIn("note.txt", execute_tool(
            "search", {"path": "./workspace", "query": "丝线"}, self.config))


class CurationTests(unittest.TestCase):
    def test_update_and_delete_reorganize_files(self):
        with tempfile.TemporaryDirectory() as folder:
            silk = Path(folder) / "silk"
            old = silk / "Y12" / "m.md"
            old.parent.mkdir(parents=True)
            old.write_text("old", encoding="utf-8")
            index_path = silk / "_index.json"
            save_index({"entries": [{
                "id": "m", "topic": "旧", "summary": "用户认为旧。",
                "xy": [["X04", "Y12"]], "keywords": ["旧"],
                "paths": ["Y12/m.md"], "created": "2026-01-01"}]},
                str(index_path))
            self.assertTrue(update_memory_entry(
                str(index_path), str(silk), "m", "新", "用户认为新。",
                [["X04", "Y14"]], ["新"])["success"])
            self.assertFalse(old.exists())
            self.assertTrue((silk / "Y14" / "m.md").exists())
            self.assertTrue(delete_memory_entry(
                str(index_path), str(silk), "m")["success"])


if __name__ == "__main__":
    unittest.main()
