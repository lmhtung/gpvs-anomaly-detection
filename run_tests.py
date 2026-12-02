"""Run all repository test suites (pytest if installed, otherwise stdlib runner).

Usage:
    python run_tests.py [path ...]
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import inspect
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback
import types
import unittest

ROOT = Path(__file__).resolve().parent
DEFAULT_TEST_FILES = [
    ROOT / 'mmd_onset' / 'tests' / 'test_mmd.py',
    ROOT / 'leakage' / 'tests' / 'test_g.py',
    ROOT / 'main-detection' / 'tests' / 'test_features_and_hoque.py',
    ROOT / 'main-detection' / 'tests' / 'test_compare.py',
]


def _install_pytest_shim():
    if 'pytest' in sys.modules:
        return
    mod = types.ModuleType('pytest')

    def fixture(func=None, *, scope='function'):
        def wrap(f):
            f._pytest_fixture = True
            f._pytest_scope = scope
            return f
        return wrap(func) if func is not None else wrap

    @contextmanager
    def raises(expected, match=None):
        try:
            yield
        except expected as exc:
            if match is not None and re.search(match, str(exc)) is None:
                raise AssertionError(f'Exception {exc!r} did not match regex {match!r}') from exc
        else:
            raise AssertionError(f'Did not raise {expected}')

    mod.fixture = fixture
    mod.raises = raises
    sys.modules['pytest'] = mod


def _run_module_file(path: Path):
    _install_pytest_shim()
    spec = importlib.util.spec_from_file_location(f'_test_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    passed = 0
    failed = []

    # 1. Run unittest.TestCase subclasses if present
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(module)
    if suite.countTestCases() > 0:
        runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
        res = runner.run(suite)
        passed += res.testsRun - len(res.failures) - len(res.errors)
        for test, tb in res.failures + res.errors:
            failed.append((f'{path.name}::{test.id()}', tb))

    # 2. Run pytest-style top-level test_* functions
    fixtures = {
        name: obj for name, obj in vars(module).items()
        if callable(obj) and getattr(obj, '_pytest_fixture', False)
    }
    module_cache = {}
    for name, obj in vars(module).items():
        if not (name.startswith('test_') and callable(obj)):
            continue
        sig = inspect.signature(obj)
        temp_dirs = []
        kwargs = {}
        try:
            for pname in sig.parameters:
                if pname == 'tmp_path':
                    td = tempfile.TemporaryDirectory()
                    temp_dirs.append(td)
                    kwargs[pname] = Path(td.name)
                elif pname in fixtures:
                    f = fixtures[pname]
                    if getattr(f, '_pytest_scope', 'function') == 'module':
                        if pname not in module_cache:
                            module_cache[pname] = f()
                        kwargs[pname] = module_cache[pname]
                    else:
                        kwargs[pname] = f()
                else:
                    raise RuntimeError(f'Unsupported fixture parameter {pname!r} in {path.name}::{name}')
            obj(**kwargs)
            print(f'PASS {path.relative_to(ROOT)}::{name}', flush=True)
            passed += 1
        except Exception:
            tb = traceback.format_exc()
            print(f'FAIL {path.relative_to(ROOT)}::{name}\n{tb}', flush=True)
            failed.append((f'{path.relative_to(ROOT)}::{name}', tb))
        finally:
            for td in temp_dirs:
                td.cleanup()

    return passed, failed


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    targets = [Path(a).resolve() for a in argv] if argv else [p for p in DEFAULT_TEST_FILES if p.is_file()]

    # Use real pytest if available
    try:
        import pytest  # noqa: F401
        cmd = [sys.executable, '-m', 'pytest', '-v', *[str(t) for t in targets]]
        raise SystemExit(subprocess.call(cmd))
    except ImportError:
        pass

    total_passed = 0
    all_failed = []
    for target in targets:
        if not target.is_file():
            print(f'ERROR: test file not found: {target}', file=sys.stderr)
            raise SystemExit(2)
        p, f = _run_module_file(target)
        total_passed += p
        all_failed.extend(f)

    print(f'\nSummary: {total_passed} passed, {len(all_failed)} failed', flush=True)
    raise SystemExit(1 if all_failed else 0)


if __name__ == '__main__':
    main()
