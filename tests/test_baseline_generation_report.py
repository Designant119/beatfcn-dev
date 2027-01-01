"""Static regression: generation report identity must record the real history_reference setting."""
import ast
from pathlib import Path
import unittest


class BaselineGenerationReportTests(unittest.TestCase):
    def test_generation_report_history_reference_is_not_hardcoded_false(self):
        source = Path(__file__).resolve().parents[1] / 'scripts' / 'run_local_song_baseline.py'
        tree = ast.parse(source.read_text())
        values = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'update'):
                for keyword in node.keywords:
                    if keyword.arg == 'history_reference':
                        values.append(keyword.value)
        self.assertTrue(values, 'generation gen.update call not found')
        for value in values:
            self.assertFalse(isinstance(value, ast.Constant) and value.value is False)
            names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
            self.assertIn('history_reference', names)


if __name__ == '__main__':
    unittest.main()
