"""Run portable tests, explicitly skipping the original-workspace audit."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODULES = (
    'test_core', 'test_fno_acquisition', 'test_learned_uq_baseline',
    'test_fno_learned_uq', 'test_allocation_control',
)
ARCHIVAL = 'tailrisk_al.tests.test_learned_uq_baseline.LearnedUQTests.test_real_plan_all_methods_tasks_budgets_and_seeds'


class ArchivalTest(unittest.TestCase):
    @unittest.skip('Requires original archived models and run records; excluded from the compact repository.')
    def test_original_workspace_audit(self):
        pass


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


if __name__ == '__main__':
    loaded = unittest.defaultTestLoader.loadTestsFromNames(
        ['tailrisk_al.tests.' + name for name in MODULES])
    tests = [ArchivalTest('test_original_workspace_audit') if t.id() == ARCHIVAL else t
             for t in flatten(loaded)]
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(tests))
    sys.exit(0 if result.wasSuccessful() else 1)
