"""Windows file-lock handling during publication and cleanup, simulated portably."""

import errno
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import speclibparallel as spl  # noqa: E402


def windows_error(code, filename=None, filename2=None):
    """Build the PermissionError that Windows raises for a file another program holds."""
    error = PermissionError(errno.EACCES, 'Access is denied', filename, None, filename2)
    error.winerror = code
    return error


def make_archive(tmp_path):
    """Create a published date directory and a staged replacement beside it."""
    parent = tmp_path / 'processed'
    products = parent / '20260605'
    stage = parent / '.20260605.run-20261207T120000Z-0123abcd.staging'
    backup = parent / '.20260605.run-20261207T120000Z-0123abcd.previous'
    products.mkdir(parents=True)
    (products / 'old.txt').write_text('old', encoding='utf-8')
    stage.mkdir()
    (stage / 'new.txt').write_text('new', encoding='utf-8')
    return stage, products, backup


def test_retry_waits_out_a_transient_lock(monkeypatch):
    """Retry the locked operation with growing pauses until the holder lets go."""
    sleeps = []
    monkeypatch.setattr(spl.time, 'sleep', sleeps.append)
    calls = []

    def operation(value):
        calls.append(value)
        if len(calls) < 3:
            raise windows_error(5, 'a', 'b')
        return 'done'

    assert spl.retry_windows_lock(operation, 'x', timeout=60) == 'done'
    assert calls == ['x', 'x', 'x']
    assert sleeps == [0.05, 0.1]


def test_retry_reports_a_lock_that_outlasts_the_timeout():
    """Raise the last error, with paths and an explanation, once the time is spent."""
    calls = []

    def operation():
        calls.append(1)
        raise windows_error(32, 'held.fits')

    with pytest.raises(PermissionError, match='still locked after 0.3 s') as caught:
        spl.retry_windows_lock(operation, timeout=0.3)
    assert 'held.fits' in str(caught.value)
    assert 1 < len(calls) < 10


def test_retry_raises_other_errors_at_once():
    """Leave existing targets and permission errors without a Windows lock code alone."""
    calls = []

    def exists():
        calls.append(1)
        raise FileExistsError(errno.EEXIST, 'exists')

    with pytest.raises(FileExistsError):
        spl.retry_windows_lock(exists)
    assert calls == [1]

    calls.clear()

    def denied():
        calls.append(1)
        raise PermissionError(errno.EACCES, 'denied')

    with pytest.raises(PermissionError):
        spl.retry_windows_lock(denied)
    assert calls == [1]


def test_install_waits_for_a_scanned_staging_directory(tmp_path, monkeypatch):
    """Install the staged products although a scanner briefly holds a staged file."""
    monkeypatch.setattr(spl.time, 'sleep', lambda seconds: None)
    stage, products, backup = make_archive(tmp_path)
    real_rename = Path.rename
    remaining = [2]

    def flaky_rename(self, target):
        if self == stage and remaining[0]:
            remaining[0] -= 1
            raise windows_error(5, str(self), str(target))
        return real_rename(self, target)

    monkeypatch.setattr(Path, 'rename', flaky_rename)
    spl.install_products(stage, products, backup)
    assert remaining == [0]
    assert (products / 'new.txt').read_text(encoding='utf-8') == 'new'
    assert (backup / 'old.txt').read_text(encoding='utf-8') == 'old'
    assert not stage.exists()


def test_install_restores_previous_products_when_the_lock_persists(tmp_path, monkeypatch):
    """Put the earlier products back and keep the staged copy if the lock never clears."""
    monkeypatch.setattr(spl, 'WINDOWS_LOCK_RETRY_SECONDS', 0.2)
    stage, products, backup = make_archive(tmp_path)
    real_rename = Path.rename

    def locked_rename(self, target):
        if self == stage:
            raise windows_error(5, str(self), str(target))
        return real_rename(self, target)

    monkeypatch.setattr(Path, 'rename', locked_rename)
    with pytest.raises(PermissionError, match='still locked'):
        spl.install_products(stage, products, backup)
    assert (products / 'old.txt').read_text(encoding='utf-8') == 'old'
    assert not backup.exists()
    assert (stage / 'new.txt').read_text(encoding='utf-8') == 'new'


def test_remove_tree_waits_out_a_locked_file(tmp_path, monkeypatch):
    """Delete a working tree once a scanner releases one of its files."""
    monkeypatch.setattr(spl.time, 'sleep', lambda seconds: None)
    tree = tmp_path / 'run-20261207T120000Z-0123abcd'
    (tree / 'sub').mkdir(parents=True)
    (tree / 'sub' / 'scanned.fits').write_bytes(b'x')
    (tree / 'run_manifest.json').write_text('{}', encoding='utf-8')
    real_unlink = os.unlink
    refused = []

    def flaky_unlink(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == 'scanned.fits' and not refused:
            refused.append(os.fspath(path))
            raise windows_error(32, os.fspath(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, 'unlink', flaky_unlink)
    spl.remove_tree(tree)
    assert refused
    assert not tree.exists()


def test_remove_tree_reports_a_persistent_lock(tmp_path, monkeypatch):
    """Raise a PermissionError, as the cleanup callers expect, when a file stays locked."""
    monkeypatch.setattr(spl, 'WINDOWS_LOCK_RETRY_SECONDS', 0.2)
    tree = tmp_path / 'run'
    tree.mkdir()
    (tree / 'held.fits').write_bytes(b'x')
    real_unlink = os.unlink

    def locked_unlink(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == 'held.fits':
            raise windows_error(32, os.fspath(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, 'unlink', locked_unlink)
    with pytest.raises(PermissionError, match='still locked'):
        spl.remove_tree(tree)
    assert (tree / 'held.fits').exists()


def test_write_json_waits_out_a_locked_report(tmp_path, monkeypatch):
    """Replace a run report although an indexer briefly holds it."""
    monkeypatch.setattr(spl.time, 'sleep', lambda seconds: None)
    real_replace = Path.replace
    refused = []

    def flaky_replace(self, target):
        if not refused:
            refused.append(str(self))
            raise windows_error(5, str(self), str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, 'replace', flaky_replace)
    report = tmp_path / 'run_manifest.json'
    spl.write_json(report, {'status': 'running'})
    assert refused
    assert json.loads(report.read_text(encoding='utf-8')) == {'status': 'running'}
    assert not (tmp_path / 'run_manifest.json.tmp').exists()
