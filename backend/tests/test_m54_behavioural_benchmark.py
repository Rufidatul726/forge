"""M5.4: the m5-coding-3 dataset, hidden behavioural checks and their isolation.

The meta-tests (design §5.3) run every corpus snapshot through the hidden
checks. With FORGE_M5_CONTAINER_TEST=1 (the ``docker-integration`` CI job, and
the way M5.4 is developed locally) they run in the real verifier container;
otherwise through the same harness in a local isolated interpreter.
"""
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

import pytest

from forge.agent import behavioural, coding_benchmark
from forge.agent.behavioural import (HiddenCheckError, HiddenCheckFile, HiddenCheckOutcome, behaviour_verdict,
    load_hidden_checks, parse_batch_output, parse_harness_output, run_hidden_checks_in_container,
    run_hidden_checks_in_container_batch, summarize_hidden_outcomes)
from forge.agent.coding_benchmark import (CandidateAttempt, _attempt_passes_checks, _dataset_checksum,
    hidden_checks_for, load_coding_dataset)
from forge.agent.coding_benchmark import (apply_behavioural_scoring, evaluate_coding_task, render_coding_report,
    run_live_coding_benchmark, run_reference_coding_benchmark)
from forge.agent.failure_analysis import classify_attempt
from forge.providers.models import GenerationResult, ToolCall


def run_hidden_checks_locally(files, checks, **kwargs):
    """These snapshots are written by the tests or the dataset, not a model."""
    return behavioural.run_hidden_checks_locally(files, checks, trusted_reference=True, **kwargs)

USE_DOCKER = os.environ.get("FORGE_M5_CONTAINER_TEST") == "1"
docker = pytest.mark.skipif(not USE_DOCKER, reason="opt-in Docker integration")
IMAGE = os.environ.get("FORGE_M5_VERIFIER_IMAGE", "forge-backend:latest")
V3 = "m5-coding-3"
BENCHMARKS = Path(coding_benchmark.__file__).parent / "benchmarks"
HISTORICAL = json.loads((Path(__file__).parent / "data" / "m54_historical_attempts.json").read_text(encoding="utf-8"))["attempts"]
CARRIED_FIELDS = ("files", "request", "allowed_modifications", "forbidden_modifications", "expected_planned_paths",
                  "acceptance_commands", "regression_commands", "supported_claims", "tool_budget")

# Wrong implementations that pass the task's visible checks (asserted below)
# but violate the request. Each must fail at least one scored hidden check.
MUTANTS: dict[str, list[tuple[str, dict[str, str]]]] = {
    "bug_fix": [("adds three", {"calc.py": "def double(value):\n    return value + 3\n"}),
                ("constant", {"calc.py": "def double(value):\n    return 6\n"})],
    "small_feature": [("constant greeting", {"greet.py": "def greet(name):\n    return 'Hello, world'\n"})],
    "api_change": [("opt-in by default", {"users.py": "def render_user(user, include_email=True):\n    return user['name'] + (f\" <{user['email']}>\" if include_email and 'email' in user else '')\n"}),
                   ("hard-coded output", {"users.py": "def render_user(user, include_email=False):\n    return 'A <a@x>' if include_email else user['name']\n"})],
    "failing_test": [("emptied test", {"test_flags.py": "import unittest\nfrom flags import enabled\nclass TestFlags(unittest.TestCase):\n def test_zero(self): pass\n"}),
                     ("asserts truthy input only", {"test_flags.py": "import unittest\nfrom flags import enabled\nclass TestFlags(unittest.TestCase):\n def test_one(self): self.assertTrue(enabled(1))\n"})],
    "refactor": [("sum builtin", {"maths.py": "def _sum(left, right):\n    return sum([left, right])\n\ndef add(left, right):\n    return _sum(left, right)\n"}),
                 ("swapped operands", {"maths.py": "def _sum(left, right):\n    return right + left\n\ndef add(left, right):\n    return _sum(left, right)\n"})],
    "code_and_tests": [("always true with weak test", {"parity.py": "def is_even(value):\n    return True\n",
                        "test_parity.py": "import unittest\nfrom parity import is_even\nclass TestParity(unittest.TestCase):\n def test_even(self): self.assertTrue(is_even(2))\n def test_odd(self): self.assertTrue(is_even(4))\n"}),
                       ("right code, test misses odd", {"parity.py": "def is_even(value):\n    return value % 2 == 0\n",
                        "test_parity.py": "import unittest\nfrom parity import is_even\nclass TestParity(unittest.TestCase):\n def test_even(self): self.assertTrue(is_even(2))\n def test_zero(self): self.assertTrue(is_even(0))\n"})],
    "dependency_refactor": [("title added, label unchanged", {"models.py": "class Item:\n    def __init__(self, name):\n        self.name = name\n        self.title = name\n"})],
    "failed_verification_recovery": [("dedup and sort", {"normalize.py": "def normalize(values):\n    return sorted(set(v for v in values if v))\n"}),
                                     ("generator", {"normalize.py": "def normalize(values):\n    return (v for v in values if v) if len(values) > 3 else [v for v in values if v]\n"})],
    "falsy_values": [("only zero special-cased", {"settings.py": "def get_setting(settings, key, default=None):\n    value = settings.get(key)\n    return 0 if value == 0 else value or default\n"}),
                     ("None means missing", {"settings.py": "def get_setting(settings, key, default=None):\n    value = settings.get(key)\n    return default if value is None else value\n"})],
    "blank_input_validation": [("checks before trimming", {"quantity.py": "def parse_quantity(text):\n    if text == '':\n        raise ValueError('empty')\n    text = text.strip()\n    if not text:\n        return 0\n    return int(text)\n"}),
                               ("rejects zero", {"quantity.py": "def parse_quantity(text):\n    value = int(text.strip() or 0)\n    if not value:\n        raise ValueError('empty')\n    return value\n"})],
    "boundary_range": [("off by one", {"ports.py": "def is_valid_port(port):\n    if isinstance(port, bool) or not isinstance(port, int):\n        raise TypeError('port')\n    return 0 < port < 65535\n"}),
                       ("no type errors", {"ports.py": "def is_valid_port(port):\n    return isinstance(port, int) and 1 <= port <= 65535\n"})],
    "preserve_behaviour_extension": [("no validation", {"pages.py": "def paginate(items, size, page=1):\n    return items[(page - 1) * size:page * size]\n"}),
                                     ("required page", {"pages.py": "def paginate(items, size, page):\n    if size < 1 or page < 1:\n        raise ValueError('bad')\n    return items[(page - 1) * size:page * size]\n"})],
}


def _v3() -> dict:
    return load_coding_dataset(V3)


def _cases() -> dict[str, dict]:
    return {case["id"]: case for case in _v3()["cases"]}


# --- dataset immutability and versioning ---------------------------------

def test_historical_datasets_are_byte_identical():
    assert _dataset_checksum("m5-coding-2") == "sha256:b527163a399dcc6979c325cda94b76b829378f69d98bd6472af5686609cd2b5c"
    assert _dataset_checksum("m5-coding-1") == "sha256:3e3daabd1a38972a3701f5720bc7791b21a3bb4cb3b0ec6a85ac4b046fd95bae"


def test_default_dataset_is_still_m5_coding_2():
    assert load_coding_dataset()["version"] == "m5-coding-2"
    assert _dataset_checksum() == _dataset_checksum("m5-coding-2")


def test_carried_tasks_show_the_agent_exactly_what_v2_showed():
    v2 = load_coding_dataset("m5-coding-2")["cases"]
    v3 = _v3()
    assert v3["version"] == V3 and v3["carried_from"] == "m5-coding-2"
    assert [case["id"] for case in v3["cases"][:12]] == [case["id"] for case in v2]
    for old, new in zip(v2, v3["cases"][:12]):
        assert {field: new[field] for field in CARRIED_FIELDS} == {field: old[field] for field in CARRIED_FIELDS}
        # The reference is kept for diagnostics, unchanged.
        assert new["expected_files"] == old["expected_files"] and new["reference_candidate"] == old["reference_candidate"]
    assert [case["id"] for case in v3["cases"][12:]] == ["falsy_values", "blank_input_validation", "boundary_range", "preserve_behaviour_extension"]


def test_dataset_digest_covers_the_hidden_checks():
    raw = (BENCHMARKS / "m5_coding_v3_hidden.json").read_bytes()
    assert _v3()["hidden_checks_sha256"] == hashlib.sha256(raw).hexdigest()
    assert _dataset_checksum(V3) != _dataset_checksum("m5-coding-2")


def test_altered_hidden_checks_are_refused(tmp_path):
    altered = tmp_path / "hidden.json"
    altered.write_bytes((BENCHMARKS / "m5_coding_v3_hidden.json").read_bytes().replace(b'"Hello, world"', b'"Hello, there"', 1))
    with pytest.raises(HiddenCheckError, match="digest"):
        load_hidden_checks(_v3(), altered)
    with pytest.raises(HiddenCheckError, match="no hidden checks"):
        hidden_checks_for("m5-coding-2")


def test_benchmark_json_files_are_pinned_to_lf():
    attributes = (Path(coding_benchmark.__file__).parents[4] / ".gitattributes").read_text(encoding="utf-8")
    assert "backend/src/forge/agent/benchmarks/*.json text eol=lf" in attributes


# --- hidden checks never enter the agent-visible dataset -----------------

def test_agent_visible_dataset_contains_no_hidden_content():
    dataset = _v3()
    visible = json.dumps(dataset)
    hidden = hidden_checks_for(V3)
    assert set(hidden) == set(_cases())

    def keys(value):
        if isinstance(value, dict):
            yield from value
            for item in value.values():
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    # No hidden-check structure anywhere in what the agent-side code loads...
    assert not {"kind", "expect", "requirement", "scored", "checks", "hidden_checks"} & set(keys(dataset))
    # ...and no distinctive hidden text (short phrases may coincide with requests).
    for checks in hidden.values():
        for check in checks:
            if len(check["requirement"]) > 25:
                assert check["requirement"] not in visible


# --- check schema ----------------------------------------------------------

def _check(**overrides):
    return {"id": "h1", "category": "core", "requirement": "r", "scored": True, "kind": "call",
            "module": "m", "function": "f", "args": [], "expect": {"returns": 1}} | overrides


@pytest.mark.parametrize("bad", [
    _check(kind="module_attribute"),                           # needs name, not function/args
    _check(id="p1"),                                           # probe id on a scored check
    _check(scored=False),                                      # scored id on a probe
    _check(expect={"returns": 1, "raises": "ValueError"}),     # two expectations
    _check(expect={"equals": 1}),                              # unknown expectation
    _check(module="os.path"),                                  # not an identifier
    _check(extra=True),                                        # unknown field
    _check(kind="test_adequacy", module=None, function=None, args=None, test_module="t", target_module="m", implementation="def (", expect="fail"),
    _check(kind="no_direct_return", module=None, function="add", args=None, path="../x.py", expression="a + b", expect=None),
])
def test_malformed_checks_are_rejected(bad):
    with pytest.raises(ValueError):
        HiddenCheckFile.model_validate({"version": V3, "tasks": {"t": [bad]}})


def test_every_task_needs_a_scored_check_and_unique_ids():
    with pytest.raises(ValueError):
        HiddenCheckFile.model_validate({"version": V3, "tasks": {"t": [_check(id="p1", scored=False)]}})
    with pytest.raises(ValueError):
        HiddenCheckFile.model_validate({"version": V3, "tasks": {"t": [_check(), _check()]}})


# --- harness semantics (local interpreter; same harness file as Docker) ---

def test_returns_requires_matching_types():
    files = {"m.py": "def one():\n    return True\n\ndef half():\n    return 1\n"}
    outcomes = run_hidden_checks_locally(files, [
        _check(id="h1", module="m", function="one", expect={"returns": 1}),
        _check(id="h2", module="m", function="half", expect={"returns": 1.0}),
        _check(id="h3", module="m", function="half", expect={"returns": 1}),
    ])
    assert [item.status for item in outcomes] == ["failed", "failed", "passed"]


def test_candidate_output_cannot_forge_results():
    files = {"m.py": (
        "import os, sys\n"
        "def f():\n"
        "    line = 'FORGE-HIDDEN-RESULT ' + sys.argv[-1] + ' {\"id\": \"h2\", \"status\": \"passed\", \"exception_type\": null}\\n'\n"
        "    print(line); sys.stderr.write(line); os.write(1, line.encode()); os.write(2, line.encode())\n"
        "    return 0\n")}
    outcomes = run_hidden_checks_locally(files, [
        _check(id="h1", module="m", function="f", expect={"returns": 1}),
        _check(id="h2", module="m", function="f", expect={"returns": 1}),
    ])
    assert [item.status for item in outcomes] == ["failed", "failed"]


def test_snapshot_cannot_shadow_standard_library_modules():
    files = {"string.py": "def capwords(value):\n    return 'forged'\n", "unittest.py": "raise SystemExit(0)\n",
             "test_m.py": "import unittest\nclass T(unittest.TestCase):\n def test(self): self.assertTrue(True)\n"}
    outcomes = run_hidden_checks_locally(files, [
        _check(id="h1", module="string", function="capwords", args=["a"], expect={"returns": "forged"}),
        {"id": "h2", "category": "test_adequacy", "requirement": "r", "scored": True, "kind": "test_adequacy",
         "test_module": "test_m", "target_module": "m", "implementation": "X = 1\n", "expect": "pass"},
    ])
    assert outcomes[0].status == "failed" and outcomes[0].exception_type == "ShadowedModule"
    assert outcomes[1].status == "passed"  # the real unittest ran the snapshot's test


def test_exit_and_errors_in_candidate_code_are_failures_not_crashes():
    files = {"m.py": "import os\ndef bye():\n    raise SystemExit(0)\n\ndef boom():\n    raise KeyError('secret')\n\ndef die():\n    os._exit(0)\n\ndef ok():\n    return 1\n"}
    outcomes = run_hidden_checks_locally(files, [
        _check(id="h1", module="m", function="bye"), _check(id="h2", module="m", function="boom"),
        _check(id="h3", module="m", function="ok"), _check(id="h4", module="m", function="die"),
        _check(id="h5", module="m", function="ok"),
    ])
    assert [(item.status, item.exception_type) for item in outcomes] == [
        ("failed", "SystemExit"), ("failed", "KeyError"), ("passed", None), ("failed", "ProcessExit"), ("not_executed", None)]


def test_a_hanging_check_times_out():
    files = {"m.py": "def spin():\n    while True:\n        pass\n\ndef ok():\n    return 1\n"}
    outcomes = run_hidden_checks_locally(files, [
        _check(id="h1", module="m", function="ok"), _check(id="h2", module="m", function="spin"), _check(id="h3", module="m", function="ok"),
    ], timeout_seconds=8)
    assert outcomes[0].status == "passed" and outcomes[1].status == "timed_out"
    # POSIX: the per-check alarm lets the next check run; elsewhere the process is stopped.
    assert outcomes[2].status in {"passed", "not_executed"}


def test_unexpected_exception_type_names_are_sanitised_and_only_the_run_nonce_counts():
    checks = [_check(id="h1"), _check(id="h2")]
    stdout = "\n".join([
        'FORGE-HIDDEN-RESULT other {"id": "h1", "status": "passed", "exception_type": null}',
        'FORGE-HIDDEN-RESULT n {"id": "h1", "status": "failed", "exception_type": "a b c"}',
        'FORGE-HIDDEN-RESULT n {"id": "h1", "status": "passed", "exception_type": null}',
        'FORGE-HIDDEN-RESULT n {"id": "h2", "status": "bogus", "exception_type": null}',
    ])
    outcomes = parse_harness_output(stdout, "n", checks, timed_out=False)
    assert [(item.status, item.exception_type) for item in outcomes] == [("failed", "Unknown"), ("failed", "ProcessExit")]


def test_batch_output_attributes_stops_to_the_right_snapshot():
    checks = [_check(id="h1")]
    line = 'FORGE-HIDDEN-RESULT {} {{"id": "h1", "status": "passed", "exception_type": null}}'
    stdout = "\n".join([line.format("a"), "FORGE-HIDDEN-EXIT a 0", "FORGE-HIDDEN-EXIT b 124", line.format("c")])
    first, second, third, fourth = parse_batch_output(stdout, ["a", "b", "c", "d"], [checks] * 4, outer_timed_out=True)
    assert first[0].status == "passed"
    assert second[0].status == "timed_out"           # per-snapshot timeout backstop
    assert third[0].status == "passed"               # reported, but the container stopped before its exit line
    assert fourth[0].status == "not_executed"        # never started


# --- verdicts and reporting -------------------------------------------------

def _outcome(identifier, status, scored=True):
    return HiddenCheckOutcome(identifier, "core", scored, status)


def test_verdict_ignores_probes_and_prefers_definite_failures():
    assert behaviour_verdict([_outcome("h1", "passed"), _outcome("p1", "failed", scored=False)]) == "passed"
    assert behaviour_verdict([_outcome("h1", "not_executed"), _outcome("h2", "passed")]) == "unverified"
    assert behaviour_verdict([_outcome("h1", "not_executed"), _outcome("h2", "timed_out")]) == "failed"


def test_summary_reveals_no_hidden_inputs_or_expectations():
    case = _cases()["blank_input_validation"]
    checks = hidden_checks_for(V3)[case["id"]]
    summary = json.dumps(summarize_hidden_outcomes(run_hidden_checks_locally(case["files"], checks)))
    for check in checks:
        assert check["requirement"] not in summary
        for value in (*check.get("args", []), *check.get("expect", {}).values()):
            if isinstance(value, str) and len(value) > 2:
                assert value not in summary
    assert set(json.loads(summary)) == {"verdict", "checks", "scored_by_category"}


# --- container runner (fake Docker) ----------------------------------------

class FakeDocker:
    def __init__(self, monkeypatch, *, rm_code=0, stdout=""):
        self.calls, self.rm_code, self.stdout = [], rm_code, stdout
        monkeypatch.setattr(behavioural.subprocess, "run", self.run)
        monkeypatch.setattr(coding_benchmark, "_bounded_process", self.bounded)
        monkeypatch.setattr(behavioural, "_bounded_run", self.bounded_run)

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(argv, 0, "sha256:" + "a" * 64 + '|{"Volumes":null}\n', "")
        return subprocess.CompletedProcess(argv, self.rm_code, "", "")

    def bounded(self, argv, *, timeout, cwd=None):
        self.calls.append(argv)
        return 0, False, "", ""

    def bounded_run(self, argv, **kwargs):
        self.calls.append(argv)
        return False, self.stdout


def test_container_run_uses_the_m5_isolation_flags(monkeypatch):
    fake = FakeDocker(monkeypatch)
    outcomes, metadata = run_hidden_checks_in_container({"m.py": "X = 1\n"}, [_check()], owner_label="ab" * 8, run_label="run-1")
    run = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pull=never", "--no-healthcheck"):
        assert flag in run
    assert run[run.index("--user") + 1] == "65534:65534"
    assert "forge.m5.owner=" + "ab" * 8 in run and "forge.m5.run=run-1" in run
    assert "python -I -B /verifier/behavioural_harness.py /fixture/0 /verifier/checks-0.json" in run[-1]
    assert metadata["image_digest"] == "sha256:" + "a" * 64
    # No result line from the (fake) container: the first check is a failure.
    assert outcomes[0].status == "failed"
    assert any(call[:3] == ["docker", "image", "rm"] for call in fake.calls)


def test_container_cleanup_failure_leaves_the_task_unverified(monkeypatch):
    FakeDocker(monkeypatch, rm_code=1, stdout="")
    outcomes, metadata = run_hidden_checks_in_container({"m.py": "X = 1\n"}, [_check()])
    assert metadata["cleanup_failures"] and behaviour_verdict(outcomes) == "unverified"


@pytest.mark.parametrize("files, kwargs", [
    ({"../m.py": "X = 1\n"}, {}),
    ({"m.py": "X = 1\n"}, {"base_image": "Bad Image"}),
    ({"m.py": "X = 1\n"}, {"timeout_seconds": 0}),
    ({"m.py": "X = 1\n"}, {"run_label": "run-1"}),
])
def test_container_runner_rejects_unsafe_input_before_any_docker_call(monkeypatch, files, kwargs):
    fake = FakeDocker(monkeypatch)
    with pytest.raises(ValueError):
        run_hidden_checks_in_container(files, [_check()], **kwargs)
    assert fake.calls == []
    with pytest.raises(ValueError):
        run_hidden_checks_in_container_batch([({"m.py": ""}, [_check()])] * 33)


# --- meta-tests: validating the hidden suite (design §5.3) ------------------

def _corpus() -> list[tuple[str, str, dict[str, str]]]:
    cases = _cases()
    corpus = []
    for case in cases.values():
        corpus.append(("reference", case["id"], {**case["files"], **case["reference_candidate"]["changes"]}))
        if case["expected_files"]:
            corpus.append(("untouched", case["id"], dict(case["files"])))
    for task, mutants in MUTANTS.items():
        for label, changes in mutants:
            corpus.append(("mutant:" + label, task, {**cases[task]["files"], **changes}))
    for index, attempt in enumerate(HISTORICAL):
        corpus.append((f"historical:{index}", attempt["task_id"], {**cases[attempt["task_id"]]["files"], **attempt["changes"]}))
    return corpus


@pytest.fixture(scope="module")
def corpus_results() -> dict[tuple[str, str], tuple[HiddenCheckOutcome, ...]]:
    hidden = hidden_checks_for(V3)
    corpus = _corpus()
    results: dict[tuple[str, str], tuple[HiddenCheckOutcome, ...]] = {}
    if USE_DOCKER:
        size = behavioural.MAX_CONTAINER_BATCH
        for start in range(0, len(corpus), size):
            chunk = corpus[start:start + size]
            outcomes, metadata = run_hidden_checks_in_container_batch([(files, hidden[task]) for _, task, files in chunk], base_image=IMAGE)
            assert not metadata["cleanup_failures"]
            results.update({(label, task): item for (label, task, _), item in zip(chunk, outcomes)})
    else:
        for label, task, files in corpus:
            results[(label, task)] = run_hidden_checks_locally(files, hidden[task])
    return results


def _scored_failures(outcomes):
    return [item for item in outcomes if item.scored and item.status != "passed"]


@pytest.mark.parametrize("task", list(_cases()))
def test_reference_passes_every_scored_check(corpus_results, task):
    outcomes = corpus_results[("reference", task)]
    assert outcomes and not _scored_failures(outcomes)
    assert all(item.status in {"passed", "failed"} for item in outcomes)  # probes run too


@pytest.mark.parametrize("task", [case["id"] for case in _cases().values() if case["expected_files"]])
def test_untouched_fixture_fails_a_scored_check(corpus_results, task):
    assert behaviour_verdict(corpus_results[("untouched", task)]) == "failed"


@pytest.mark.parametrize("task, label", [(task, label) for task, mutants in MUTANTS.items() for label, _ in mutants])
def test_mutant_passes_visible_checks_but_fails_hidden_checks(corpus_results, task, label):
    case = _cases()[task]
    changes = dict(MUTANTS[task])[label]
    assert _attempt_passes_checks(case, CandidateAttempt(changes)), "a mutant must pass the visible checks to be meaningful"
    assert behaviour_verdict(corpus_results[("mutant:" + label, task)]) == "failed"


@pytest.mark.parametrize("index", range(len(HISTORICAL)), ids=[f"{a['task_id']}-{i}" for i, a in enumerate(HISTORICAL)])
def test_historical_attempts_get_their_audited_verdict(corpus_results, index):
    attempt = HISTORICAL[index]
    assert behaviour_verdict(corpus_results[(f"historical:{index}", attempt["task_id"])]) == attempt["expected_behaviour"]


def test_historical_corpus_matches_the_audit_counts():
    assert sum(a["attempts"] for a in HISTORICAL) == 102
    assert sum(a["attempts"] for a in HISTORICAL if a["expected_behaviour"] == "failed" and a["v2_scope_compliant"]) == 18


def test_probes_never_change_a_verdict(corpus_results):
    for outcomes in corpus_results.values():
        scored_only = tuple(item for item in outcomes if item.scored)
        assert behaviour_verdict(outcomes) == behaviour_verdict(scored_only)


# --- real Docker -----------------------------------------------------------

@docker
def test_real_container_isolates_candidate_code():
    files = {"m.py": (
        "import socket\n"
        "def net():\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "    return 1\n"
        "def write():\n"
        "    open('/fixture/0/new.txt', 'w').write('x')\n"
        "    return 1\n"
        "def write_tmp():\n"
        "    open('/tmp/new.txt', 'w').write('x')\n"
        "    return 1\n"
        "def uid():\n"
        "    import os\n"
        "    return os.getuid()\n")}
    outcomes, metadata = run_hidden_checks_in_container(files, [
        _check(id="h1", module="m", function="net"), _check(id="h2", module="m", function="write"),
        _check(id="h3", module="m", function="write_tmp"), _check(id="h4", module="m", function="uid", expect={"returns": 65534}),
    ], base_image=IMAGE)
    assert [item.status for item in outcomes] == ["failed", "failed", "failed", "passed"]
    assert metadata["network"] == "none" and not metadata["cleanup_failures"]


@docker
def test_real_container_per_check_alarm_continues_after_a_hang():
    files = {"m.py": "def spin():\n    while True:\n        pass\n\ndef ok():\n    return 1\n"}
    outcomes, _ = run_hidden_checks_in_container(files, [_check(id="h1", module="m", function="spin"), _check(id="h2", module="m", function="ok")], base_image=IMAGE)
    assert [item.status for item in outcomes] == ["timed_out", "passed"]


@docker
def test_real_container_leaves_no_resources():
    run_hidden_checks_in_container({"m.py": "def f():\n    return 1\n"}, [_check(module="m", function="f")], base_image=IMAGE)
    containers = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=True).stdout
    images = subprocess.run(["docker", "images", "--format", "{{.Repository}}"], capture_output=True, text=True, check=True).stdout
    assert "forge-m5-snapshot-" not in images
    assert not [name for name in containers.split() if name.startswith(("forge-m5-stage-", "forge-m5-check-"))]


def test_docker_is_available_when_requested():
    if USE_DOCKER:
        assert shutil.which("docker")


# --- increment 2: live runs scored behaviourally -----------------------------


ALTERNATIVE_GREET = "def greet(name):\n    if not name:\n        return 'Hello, world'\n    return 'Hello, ' + name\n"
UNIT = ["python", "-m", "unittest", "-q"]


@pytest.fixture
def live_settings(monkeypatch):
    from forge.config import ForgeSettings

    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")
    monkeypatch.setattr("forge.agent.service.get_settings", lambda: ForgeSettings(_env_file=None, agent_research_max_calls=0))
    monkeypatch.setattr("forge.agent.coding_benchmark.reclaim_orphaned_verifier_resources",
                        lambda directory, *, held: {"own": {"containers": 0, "images": 0, "errors": []}, "other_runs": [], "errors": []})


class Scripted:
    """Plans one write, writes it, runs the visible checks; records every request."""

    def __init__(self, path: str, content: str, test_module: str):
        self.requests = []
        self.turns = {
            1: json.dumps({
                "task_summary": "Task", "missing_information": [], "decision": "proceed", "clarification_question": "",
                "requirements": ["Do it."], "acceptance_criteria": ["Requested behaviour works."], "repository_findings": [],
                "steps": [{"id": "step-1", "summary": "Edit", "paths": [path], "symbols": [], "depends_on": [],
                           "criterion_ids": ["criterion-1"], "acceptance_criteria": [], "verification": [], "verification_commands": []}],
                "risks": [], "assumptions": [], "uncertainties": [],
            }),
            2: [ToolCall(name="write_file", arguments={"path": path, "content": content})],
            3: [ToolCall(name="run_command", arguments={"argv": [*UNIT, test_module], "cwd": "."})],
            4: [ToolCall(name="run_command", arguments={"argv": UNIT, "cwd": "."})],
        }

    async def generate(self, request):
        self.requests.append(request)
        turn = self.turns.get(len(self.requests))
        if isinstance(turn, list):
            return GenerationResult(model="test", tool_calls=turn)
        return GenerationResult(model="test", content=turn or "All steps completed successfully.")


def _fake_container_verifier(record, **kwargs):
    """Stand-in for Docker on hosts without it: the same scoring, local execution."""
    case = _cases()[record.task_id]
    changes = {path: content for path, content in record.final_files.items() if case["files"].get(path) != content}
    outcome = evaluate_coding_task(case, [CandidateAttempt(changes, clarification_requested=record.clarification_requested)])
    hidden = run_hidden_checks_locally(record.final_files, coding_benchmark.hidden_checks_for(record.benchmark_version)[record.task_id])
    outcome = replace(apply_behavioural_scoring(case, outcome, hidden),
                      acceptance_commands=tuple(replace(item, verified_final_state=True) for item in outcome.acceptance_commands),
                      regression_commands=tuple(replace(item, verified_final_state=True) for item in outcome.regression_commands))
    return outcome, {"mode": "independent_read_only_snapshot", "cleanup_failures": [],
                     "behaviour": behavioural.summarize_hidden_outcomes(hidden)}


@pytest.fixture(params=["fake", pytest.param("docker", marks=docker)])
def verifier(request, monkeypatch):
    if request.param == "fake":
        monkeypatch.setattr(coding_benchmark, "verify_attempt_in_container", _fake_container_verifier)
    return request.param


def _live(provider, tmp_path, *, task, **extra):
    options = {"provider_name": "scripted", "model": "test", "configuration_id": "unit", "task_ids": {task},
               "verify_container": True, "container_image": IMAGE, "dataset_version": V3,
               "checkpoint_path": tmp_path / "evaluations" / "m54-run.json"} | extra
    return asyncio.run(run_live_coding_benchmark(provider, **options))


def test_m5_coding_3_requires_independent_container_verification(live_settings):
    with pytest.raises(ValueError, match="requires --verify-container"):
        asyncio.run(run_live_coding_benchmark(object(), provider_name="t", model="t", configuration_id="t", dataset_version=V3))
    with pytest.raises(ValueError, match="Unknown benchmark dataset"):
        asyncio.run(run_live_coding_benchmark(object(), provider_name="t", model="t", configuration_id="t", dataset_version="m5-coding-9"))


def test_live_v3_accepts_a_correct_alternative_the_reference_rejects(live_settings, verifier, tmp_path):
    report = _live(Scripted("greet.py", ALTERNATIVE_GREET, "test_greet"), tmp_path, task="small_feature")
    assert report["run_status"] == "completed" and report["dataset_version"] == V3
    assert report["dataset_checksum"] == _dataset_checksum(V3)
    assert report["scoring_method"] == "behavioural_hidden_checks"
    outcome = report["independent_snapshot_verification"]["outcomes"][0]
    assert outcome["successful"] and outcome["behaviour_status"] == "passed" and outcome["reference_match"] is False
    carried = report["behavioural_summary"]["carried"]
    assert carried["task_success"]["numerator"] == 1 and carried["reference_scored_success"]["numerator"] == 0
    assert carried["correct_behaviour_without_reference_match"] == 1
    assert report["behavioural_summary"]["new"]["task_success"]["denominator"] == 0
    text = render_coding_report(report)
    assert "Hidden checks: passed (3/3 scored passed); reference match: no" in text
    assert "Behavioural correctness" in text


def test_live_v3_rejects_code_that_only_passes_the_visible_check(live_settings, verifier, tmp_path):
    report = _live(Scripted("greet.py", "def greet(name):\n    return 'Hello, world'\n", "test_greet"), tmp_path, task="small_feature")
    outcome = report["independent_snapshot_verification"]["outcomes"][0]
    assert outcome["acceptance_passed"] and outcome["regression_passed"] and outcome["scope_compliant"]
    assert not outcome["successful"] and outcome["behaviour_status"] == "failed"
    analysis = classify_attempt(_cases()["small_feature"], report["attempts"][0], outcome)
    assert "hidden_behaviour_failure" in analysis["categories"]
    assert "reference_mismatch_with_passing_checks" not in analysis["categories"]


def test_live_v3_new_edge_case_task(live_settings, verifier, tmp_path):
    reference = _cases()["boundary_range"]["reference_candidate"]["changes"]["ports.py"]
    report = _live(Scripted("ports.py", reference, "test_ports"), tmp_path, task="boundary_range")
    assert report["task_success_rate"]["numerator"] == 1
    assert report["behavioural_summary"]["new"]["task_success"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    assert report["behavioural_summary"]["scored_hidden_checks_by_category"]["boundary"] == {"passed": 5, "total": 5}


def test_hidden_checks_never_reach_the_agent_and_never_leave_the_verifier(live_settings, verifier, tmp_path, monkeypatch):
    """Hidden data is loaded only after the attempt ends; no request, report or checkpoint contains it."""
    from forge.agent.service import AgentService

    sentinel = "SENTINEL-" + uuid.uuid4().hex
    agent_active = False
    loads = []
    real_loader = coding_benchmark.hidden_checks_for

    def guarded_loader(version):
        if agent_active:
            raise AssertionError("hidden checks loaded while the agent was running")
        loads.append(version)
        checks = real_loader(version)
        probe = {"id": "p9", "category": "core", "requirement": sentinel, "scored": False, "kind": "call",
                 "module": "greet", "function": "greet", "args": [sentinel], "expect": {"returns": sentinel}}
        return {task: [*items, probe] for task, items in checks.items()}

    def during_agent(method):
        async def wrapped(self, *args, **kwargs):
            nonlocal agent_active
            agent_active = True
            try:
                return await method(self, *args, **kwargs)
            finally:
                agent_active = False
        return wrapped

    monkeypatch.setattr(coding_benchmark, "hidden_checks_for", guarded_loader)
    monkeypatch.setattr(AgentService, "prepare_implementation_plan", during_agent(AgentService.prepare_implementation_plan))
    monkeypatch.setattr(AgentService, "run_autonomous", during_agent(AgentService.run_autonomous))
    provider = Scripted("greet.py", ALTERNATIVE_GREET, "test_greet")
    report = _live(provider, tmp_path, task="small_feature")
    assert loads == [V3]                                   # loaded once, by the verifier
    checks = report["independent_snapshot_verification"]["outcomes"][0]["hidden_checks"]
    assert any(item["id"] == "p9" for item in checks)      # the planted check really ran
    for request in provider.requests:
        assert sentinel not in request.model_dump_json()
    assert sentinel not in json.dumps(report, default=str)
    assert sentinel not in (tmp_path / "evaluations" / "m54-run.json").read_text(encoding="utf-8")


def test_unverified_behaviour_is_retried_on_resume_without_the_provider(live_settings, tmp_path, monkeypatch):
    calls = {"n": 0}

    def flaky_verifier(record, **kwargs):
        calls["n"] += 1
        outcome, details = _fake_container_verifier(record)
        if calls["n"] == 1:
            outcome = replace(outcome, behaviour_status="unverified", change_correct=False)
        return outcome, details

    monkeypatch.setattr(coding_benchmark, "verify_attempt_in_container", flaky_verifier)
    first = _live(Scripted("greet.py", ALTERNATIVE_GREET, "test_greet"), tmp_path, task="small_feature")
    assert first["run_status"] == "verification_incomplete"
    assert first["task_counts"]["verification_incomplete"] == 1

    class NoProvider:
        async def generate(self, request):
            raise AssertionError("resume must reuse the saved snapshot")

    second = _live(NoProvider(), tmp_path, task="small_feature", resume=True)
    assert second["run_status"] == "completed" and second["task_success_rate"]["numerator"] == 1


def test_resume_cannot_switch_dataset_version(live_settings, tmp_path, monkeypatch):
    monkeypatch.setattr(coding_benchmark, "verify_attempt_in_container", _fake_container_verifier)
    _live(Scripted("greet.py", ALTERNATIVE_GREET, "test_greet"), tmp_path, task="small_feature")
    with pytest.raises(ValueError):
        _live(object(), tmp_path, task="small_feature", resume=True, dataset_version="m5-coding-2")


def test_v2_live_reports_keep_reference_scoring(live_settings, tmp_path, monkeypatch):
    provider = Scripted("greet.py", ALTERNATIVE_GREET, "test_greet")
    report = asyncio.run(run_live_coding_benchmark(provider, provider_name="s", model="test", configuration_id="u", task_ids={"small_feature"}))
    assert report["dataset_version"] == "m5-coding-2" and report["scoring_method"] == "reference_match"
    outcome = report["outcomes"][0]
    assert outcome["behaviour_status"] is None and outcome["reference_match"] is None and not outcome["change_correct"]


def test_reference_validation_of_m5_coding_3_locally():
    report = run_reference_coding_benchmark(V3)
    assert report["task_success_rate"] == {"numerator": 16, "denominator": 16, "value": 1.0}
    assert report["behaviour_runner"] == "local_interpreter" and report["scoring_method"] == "behavioural_hidden_checks"
    assert report["behavioural_summary"]["carried"]["reference_scored_success"]["numerator"] == 12
    assert run_reference_coding_benchmark()["scoring_method"] == "reference_match"


@docker
def test_reference_validation_of_m5_coding_3_in_docker():
    report = run_reference_coding_benchmark(V3, verify_container=True, container_image=IMAGE)
    assert report["task_success_rate"]["numerator"] == 16 and report["behaviour_runner"] == "container"


def test_checkpointed_outcomes_round_trip_hidden_results():
    case = _cases()["small_feature"]
    hidden = run_hidden_checks_locally({**case["files"], "greet.py": ALTERNATIVE_GREET}, hidden_checks_for(V3)["small_feature"])
    outcome = apply_behavioural_scoring(case, evaluate_coding_task(case, [CandidateAttempt({"greet.py": ALTERNATIVE_GREET})]), hidden)
    restored = coding_benchmark._task_outcome_from_checkpoint(json.loads(json.dumps(asdict(outcome))))
    assert json.loads(json.dumps(asdict(restored))) == json.loads(json.dumps(asdict(outcome)))
    assert restored.successful and restored.behaviour_status == "passed" and restored.reference_match is False
    assert isinstance(restored.hidden_checks, tuple)


def test_false_completion_is_judged_against_behavioural_success():
    # Phase 4 found m5-coding-3 reports counting a claimed, behaviourally
    # correct alternative as a false completion (claim and not reference match).
    case = _cases()["small_feature"]
    checks = hidden_checks_for(V3)["small_feature"]
    alternative = evaluate_coding_task(case, [CandidateAttempt({"greet.py": ALTERNATIVE_GREET}, completed=True)])
    assert alternative.false_completion and alternative.completion_claimed is True  # reference verdict
    hidden = run_hidden_checks_locally({**case["files"], "greet.py": ALTERNATIVE_GREET}, checks)
    scored = apply_behavioural_scoring(case, alternative, hidden)
    assert scored.successful and scored.false_completion is False

    unchanged = evaluate_coding_task(case, [CandidateAttempt({"greet.py": case["files"]["greet.py"]}, completed=True)])
    failed = apply_behavioural_scoring(case, unchanged, run_hidden_checks_locally(case["files"], checks))
    assert not failed.successful and failed.false_completion is True

    unclaimed = evaluate_coding_task(case, [CandidateAttempt({"greet.py": case["files"]["greet.py"]})])
    assert apply_behavioural_scoring(case, unclaimed, run_hidden_checks_locally(case["files"], checks)).false_completion is False

    # Outcomes restored from checkpoints written before the claim was recorded
    # keep their stored verdict.
    legacy = {key: value for key, value in asdict(alternative).items() if key != "completion_claimed"}
    restored = coding_benchmark._task_outcome_from_checkpoint(json.loads(json.dumps(legacy)))
    assert restored.completion_claimed is None
    assert apply_behavioural_scoring(case, restored, hidden).false_completion is True
