"""The Trinity adapter keeps the notebook's experiment code intact."""
import json
from pathlib import Path
import unittest

from experiments.arxiv.run_trinity import CELLS, prepared_cells


class NotebookCellsTest(unittest.TestCase):
    def test_only_device_and_config_location_change(self):
        path = Path(__file__).resolve().parents[1] / "experiments/colab/gpu_runs.ipynb"
        notebook = json.loads(path.read_text())
        prepared = prepared_cells(notebook, "mps")
        original = {i: "".join(notebook["cells"][i]["source"]) for i in CELLS}
        for i in (16, 18, 20):
            self.assertEqual(prepared[i], original[i])
        for i in (10, 12):
            self.assertEqual(prepared[i].replace("'mps'", '"cuda"'), original[i])
        self.assertEqual(prepared[14].replace("CFG = RUN_CONFIG",
                         'CFG = CODE / "experiments/configs/alignment-arxiv.json"'), original[14])
        for source in prepared.values():
            compile(source, "notebook", "exec")


if __name__ == "__main__":
    unittest.main()
