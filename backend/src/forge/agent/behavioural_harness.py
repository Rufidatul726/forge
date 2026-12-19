"""Trusted runner for M5.4 hidden behavioural checks.

Run as a script, never imported by agent code::

    python -I -B behavioural_harness.py SNAPSHOT_DIR CHECKS_JSON NONCE

It uses only the standard library so it can be copied unchanged into the
verification container. Checks are declarative (see ``forge.agent.behavioural``
for the schema and validation); this file only interprets them.

Output contract: exactly one line per check, in order, written to the
original stdout file descriptor as soon as the check finishes::

    FORGE-HIDDEN-RESULT <nonce> {"id": ..., "status": ..., "exception_type": ...}

Before any check runs, file descriptors 1 and 2 are pointed at the null
device, so output from the code under test cannot reach the result stream or
grow it. ``-I`` keeps the working directory and this script's directory off
``sys.path``; the snapshot is *appended*, so a snapshot file cannot shadow a
standard-library module, and every imported target must resolve inside the
snapshot.

Limitation (documented in docs/M5.4_BEHAVIOURAL_BENCHMARK.md §6): code under
test runs in this process and could inspect it. The harness guards against
accidental interference, not against code written to defeat the benchmark.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import signal
import sys
import types
import unittest

RESULT_PREFIX = "FORGE-HIDDEN-RESULT"
PER_CHECK_SECONDS = 5


class _Timeout(BaseException):
    """Raised by the per-check alarm; a BaseException so `except Exception` in tested code cannot swallow it."""


class InvalidCheck(Exception):
    """The check definition is malformed: a dataset defect, never the candidate's fault."""


class CheckFailed(Exception):
    """The candidate's behaviour did not meet the expectation."""


def _strict_equal(actual: object, expected: object) -> bool:
    """Equality that also requires matching types, recursively (so 1 != 1.0 != True)."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_strict_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_strict_equal(actual[key], expected[key]) for key in expected)
    return actual == expected


class _Runner:
    def __init__(self, snapshot: str) -> None:
        self.snapshot = os.path.realpath(snapshot)

    def import_target(self, name: str) -> types.ModuleType:
        if not isinstance(name, str) or not name.isidentifier():
            raise InvalidCheck("module")
        module = importlib.import_module(name)
        location = getattr(module, "__file__", None)
        if not location or os.path.dirname(os.path.realpath(location)) != self.snapshot:
            # A stdlib or site module of the same name, or an injected module.
            raise CheckFailed("ShadowedModule")
        return module

    def decode(self, value: object) -> object:
        if isinstance(value, list):
            return [self.decode(item) for item in value]
        if isinstance(value, dict):
            if len(value) == 1 and next(iter(value)).startswith("$"):
                marker, body = next(iter(value.items()))
                if marker == "$namespace" and isinstance(body, dict):
                    return types.SimpleNamespace(**{key: self.decode(item) for key, item in body.items()})
                if marker == "$call" and isinstance(body, dict):
                    return self.call(body)
                raise InvalidCheck("marker")
            return {key: self.decode(item) for key, item in value.items()}
        return value

    def call(self, spec: dict) -> object:
        function = getattr(self.import_target(spec["module"]), spec["function"])
        args = self.decode(spec.get("args", []))
        kwargs = self.decode(spec.get("kwargs", {}))
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            raise InvalidCheck("arguments")
        return function(*args, **kwargs)

    def expect(self, expectation: dict, produce) -> None:
        if "raises" in expectation:
            name = expectation["raises"]
            try:
                produce()
            except _Timeout:
                raise
            except BaseException as exc:  # noqa: BLE001 - classified by name below
                if any(cls.__name__ == name for cls in type(exc).__mro__):
                    return
                raise
            raise CheckFailed("DidNotRaise")
        result = produce()
        if "returns" in expectation:
            if not _strict_equal(result, expectation["returns"]):
                raise CheckFailed("WrongResult")
        elif "has_attribute" in expectation:
            name, present = expectation["has_attribute"]
            if hasattr(result, name) is not present:
                raise CheckFailed("WrongAttributes")
        else:
            raise InvalidCheck("expect")

    def run(self, check: dict) -> None:
        kind = check.get("kind")
        if kind == "call":
            def produce():
                result = self.call(check)
                return getattr(result, check["result_attribute"]) if "result_attribute" in check else result
            self.expect(check["expect"], produce)
        elif kind == "module_attribute":
            self.expect(check["expect"], lambda: getattr(self.import_target(check["module"]), check["name"]))
        elif kind == "no_direct_return":
            self.no_direct_return(check)
        elif kind == "test_adequacy":
            self.test_adequacy(check)
        else:
            raise InvalidCheck("kind")

    def no_direct_return(self, check: dict) -> None:
        """The named function must exist and must not directly return the given expression."""
        path = os.path.join(self.snapshot, check["path"])
        try:
            with open(path, encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
        except (OSError, SyntaxError, ValueError) as exc:
            raise CheckFailed(type(exc).__name__) from None
        target = ast.dump(ast.parse(check["expression"], mode="eval").body)
        functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == check["function"]]
        if not functions:
            raise CheckFailed("MissingFunction")
        for node in ast.walk(functions[-1]):
            if isinstance(node, ast.Return) and node.value is not None and ast.dump(node.value) == target:
                raise CheckFailed("NotExtracted")

    def test_adequacy(self, check: dict) -> None:
        """Run the candidate's own test module against a trusted implementation of its target."""
        implementation, outcome = check["implementation"], check["expect"]
        if outcome not in {"pass", "fail"}:
            raise InvalidCheck("expect")
        if implementation != "$snapshot":
            module = types.ModuleType(check["target_module"])
            module.__file__ = os.path.join(self.snapshot, check["target_module"] + ".py")
            exec(compile(implementation, f"<hidden {check['target_module']}>", "exec"), module.__dict__)
            sys.modules[check["target_module"]] = module
        try:
            tests = self.import_target(check["test_module"])
        except (ImportError, SyntaxError) as exc:
            raise CheckFailed(type(exc).__name__) from None
        suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
        with open(os.devnull, "w", encoding="utf-8") as sink:
            result = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
        if result.testsRun == 0:
            raise CheckFailed("NoTests")
        if result.wasSuccessful() != (outcome == "pass"):
            raise CheckFailed("TestsPassed" if outcome == "fail" else "TestsFailed")


def _alarm(_signum, _frame):
    raise _Timeout


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        return 2
    snapshot, checks_path, nonce = argv[1:]
    with open(checks_path, encoding="utf-8") as handle:
        checks = json.load(handle)
    result_fd = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")
    sys.path[:] = [entry for entry in sys.path if entry not in ("", ".")]
    sys.path.append(os.path.realpath(snapshot))
    runner = _Runner(snapshot)
    baseline = set(sys.modules)
    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        signal.signal(signal.SIGALRM, _alarm)
    for check in checks:
        status, exception_type = "passed", None
        try:
            if has_alarm:
                signal.alarm(PER_CHECK_SECONDS)
            runner.run(check)
        except _Timeout:
            status, exception_type = "timed_out", None
        except InvalidCheck:
            status, exception_type = "not_executed", "InvalidCheck"
        except CheckFailed as exc:
            status, exception_type = "failed", str(exc)
        except (KeyError, TypeError) as exc:
            # A missing field in the check itself, or a candidate error. Only the
            # class name is reported; the message could quote hidden values.
            status, exception_type = "failed", type(exc).__name__
        except BaseException as exc:  # noqa: BLE001 - SystemExit from candidate code is a failure too
            status, exception_type = "failed", type(exc).__name__
        finally:
            if has_alarm:
                signal.alarm(0)
            for name in set(sys.modules) - baseline:
                del sys.modules[name]
        line = json.dumps({"id": check.get("id"), "status": status, "exception_type": exception_type}, sort_keys=True)
        os.write(result_fd, f"{RESULT_PREFIX} {nonce} {line}\n".encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
