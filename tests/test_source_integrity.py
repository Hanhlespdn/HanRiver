"""Standard-library tests: original source files match archived digests and parse."""
import ast, hashlib, json, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
class SourceIntegrity(unittest.TestCase):
    def test_archived_sources(self):
        for scope,n in [('SHAN',12),('Unified',10)]:
            expected=json.loads((ROOT/'audit'/scope/'Code_SHA256.json').read_text())
            self.assertEqual(len(expected),n)
            self.assertEqual({p.name for p in (ROOT/'source'/scope).glob('*.py')},set(expected))
            for name,h in expected.items():
                p=ROOT/'source'/scope/name
                with self.subTest(scope=scope,name=name):
                    self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),h)
                    ast.parse(p.read_text(encoding='utf-8-sig'))

if __name__=='__main__': unittest.main()
