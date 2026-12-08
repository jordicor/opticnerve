"""The engine stays product-neutral: products bring their names, apps and texts through their profiles."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The products built on Opticnerve are never named in its code.
FORBIDDEN = re.compile(r"jibwing|mycamisalive", re.IGNORECASE)
TEXT = {".py", ".js", ".html", ".css", ".json", ".md", ".yaml", ".toml", ".txt"}


class BoundaryTests(unittest.TestCase):
    def test_engine_code_and_tests_name_no_product(self):
        found = []
        for folder in ("opticnerve", "tests"):
            for path in sorted((ROOT / folder).rglob("*")):
                if path.suffix not in TEXT or path == Path(__file__).resolve() or "__pycache__" in path.parts:
                    continue
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if FORBIDDEN.search(line):
                        found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
        self.assertEqual(found, [], "Product-specific text belongs in products/<name>/ (its profile, app or guide)")


if __name__ == "__main__":
    unittest.main()
