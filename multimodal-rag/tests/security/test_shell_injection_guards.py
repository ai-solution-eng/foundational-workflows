"""Regression pins for the shell-execution sinks AEGIS flagged (AEGIS-SAST-004).

Two sinks handed a STRING to a shell:

* ``hardlinker.py::secret_scan_gate`` -- ``os.system(f'bash "{scanner}" "{dest}"')``;
* ``openwebui_extension/sql_lessons/eval/replay.py::run_executor`` --
  ``subprocess.run(executor, shell=True, ...)``.

Both now take an argv list with no shell.  These tests assert the OBSERVABLE
contract -- shell metacharacters stay literal, one argv element per argument, and
the fail-closed secret gate still exits 1 -- so they fail if either sink regains
shell semantics, regardless of how the source is written.

Offline: the "scanner" is a two-line bash script in ``tmp_path``; nothing touches
the network or the repository.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, str(REPO))

import hardlinker  # noqa: E402  (repo-root script; import is safe, nothing runs at import)


def _load_replay_module():
    """Import the SQL-lessons replay harness by path (it is not on sys.path)."""
    path = REPO / "openwebui_extension" / "sql_lessons" / "eval" / "replay.py"
    spec = importlib.util.spec_from_file_location("sql_lessons_replay_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def replay():
    return _load_replay_module()


# ---------------------------------------------------------------------------
# replay.py::run_executor -- the question travels on stdin, the executor is argv
# ---------------------------------------------------------------------------


def test_executor_does_not_interpret_shell_metacharacters(replay) -> None:
    """The old shell=True ran both echoes; an argv list keeps the `;` literal."""
    out = replay.run_executor("echo hello; echo injected", "")
    assert out == "hello; echo injected", f"shell semantics are back: {out!r}"


def test_executor_does_not_expand_command_substitution(replay) -> None:
    """`$(...)` must stay a literal argument, not run a subshell."""
    out = replay.run_executor("echo $(id -un)", "")
    assert out == "$(id -un)", f"a command substitution was executed: {out!r}"


def test_executor_still_feeds_the_question_on_stdin(replay) -> None:
    out = replay.run_executor("cat", "the question")
    assert out == "the question"


def test_unparsable_executor_returns_the_error_contract(replay) -> None:
    """An unbalanced quote used to be shell text; now shlex raises and is reported."""
    out = replay.run_executor('echo "unterminated', "")
    assert out.startswith("<executor error> unparsable executor")


def test_empty_executor_returns_the_error_contract(replay) -> None:
    assert replay.run_executor("   ", "").startswith("<executor error> empty executor command")


def test_missing_executor_binary_returns_the_error_contract(replay) -> None:
    out = replay.run_executor("definitely-not-a-real-binary-xyz", "")
    assert out.startswith("<executor error>")


def test_non_executable_and_directory_executors_return_the_error_contract(replay, tmp_path) -> None:
    """Every OSError surfaces as the error string -- under shell=True these were rc 126/127.

    A bare FileNotFoundError catch would let these two crash the whole replay run.
    """
    not_executable = tmp_path / "plain.txt"
    not_executable.write_text("not a program\n")
    assert replay.run_executor(str(not_executable), "").startswith("<executor error>")
    assert replay.run_executor(str(tmp_path), "").startswith("<executor error>")


# ---------------------------------------------------------------------------
# hardlinker.py::secret_scan_gate -- argv list, fail-closed
# ---------------------------------------------------------------------------


def _scanner(tmp_path: Path, name: str, rc: int) -> Path:
    script = tmp_path / name
    script.write_text(f"#!/usr/bin/env bash\nexit {rc}\n")
    script.chmod(0o755)
    return script


def test_gate_passes_a_clean_scan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scanner = _scanner(tmp_path, "clean.sh", 0)
    hardlinker.secret_scan_gate(str(tmp_path), str(scanner))
    assert "Secret scan gate: CLEAN" in capsys.readouterr().out


def test_gate_fails_closed_when_a_secret_is_found(tmp_path: Path) -> None:
    scanner = _scanner(tmp_path, "dirty.sh", 1)
    with pytest.raises(SystemExit) as excinfo:
        hardlinker.secret_scan_gate(str(tmp_path), str(scanner))
    assert excinfo.value.code == 1


def test_gate_fails_closed_when_the_scanner_cannot_run(tmp_path: Path) -> None:
    """A missing scanner must never look like a clean scan."""
    with pytest.raises(SystemExit) as excinfo:
        hardlinker.secret_scan_gate(str(tmp_path), str(tmp_path / "does-not-exist.sh"))
    assert excinfo.value.code == 1


def test_gate_passes_paths_unreparsed_as_single_argv_elements(tmp_path: Path) -> None:
    """The old f-string would break on a quote; an argv list must not.

    The scanner records the exact argv it received, so a space, a semicolon and a
    double quote in the dest path all have to arrive intact as ONE argument.
    """
    seen = tmp_path / "argv.txt"
    scanner = tmp_path / "record.sh"
    scanner.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$#" "$@" > "{seen}"\nexit 0\n')
    scanner.chmod(0o755)
    tricky = tmp_path / 'dest with space;and"quote'
    tricky.mkdir()
    hardlinker.secret_scan_gate(str(tricky), str(scanner))
    recorded = seen.read_text().splitlines()
    assert recorded[0] == "1", f"expected exactly one positional arg, got {recorded}"
    assert recorded[1] == str(tricky), "the dest path was split or reinterpreted"
