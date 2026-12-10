"""The engine does not depend on product packages; comments and regression tests may name them."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_PACKAGES = {"jibwing", "mycamisalive"}


class BoundaryTests(unittest.TestCase):
    def test_engine_does_not_import_product_packages(self):
        found = []
        for path in sorted((ROOT / "opticnerve").rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module or ""]
                else:
                    continue
                if any(module.split(".")[0] in PRODUCT_PACKAGES for module in modules):
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
        self.assertEqual(found, [], "The engine must not import products; product-specific content comes from profiles")


if __name__ == "__main__":
    unittest.main()
