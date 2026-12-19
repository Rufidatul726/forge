"""M5.4 increment 3: re-score saved m5-coding-2 attempts under m5-coding-3.

The carried m5-coding-3 tasks show the agent exactly what m5-coding-2 showed,
so a saved v2 attempt is also a valid v3 attempt. Re-scoring it compares the
two methodologies on identical code, without model variance and without any
provider call.

Evidence rules:

* Sources must be completed live reports, independently verified in a
  container, from a clean tree, on ``m5-coding-2`` (either line-ending
  encoding of its bytes, see ``_v2_checksums``), all on **one**
  verifier image digest.
* Each attempt's visible-check outcome is reused from the source report: it is
  the independent read-only result on that same image. Only the hidden
  checks are new, and they run on that digest (a different local image is
  refused).
* Sources are read, never written; the output may not overwrite a source.
  Tasks without a completed independent verification are listed as not
  re-scored, with their state, and stay in no denominator.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from typing import Any

from forge.agent.coding_benchmark import (DATASET_PATH, _dataset_checksum, _task_outcome_from_checkpoint, _ratio,
    apply_behavioural_scoring, hidden_checks_for, load_coding_dataset)

def _v2_checksums() -> dict[str, str]:
    """Checksums of the m5-coding-2 bytes with LF endings (the committed file)
    and with CRLF endings (what a Windows checkout with core.autocrlf=true gave
    the M5.3 rounds before the benchmark JSON was pinned to LF). Both are
    derived from the committed file, so they cannot drift from it.
    """
    raw = DATASET_PATH.read_bytes()
    lf = "sha256:" + hashlib.sha256(raw).hexdigest()
    crlf = "sha256:" + hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()
    if lf != _dataset_checksum("m5-coding-2"):
        raise ValueError("m5-coding-2 checksum mismatch")
    return {lf: "lf", crlf: "crlf"}


class RescoringError(ValueError):
    """A source cannot be used as comparable evidence."""


def _validate_source(path: Path, report: dict[str, Any], accepted: dict[str, str]) -> None:
    def refuse(reason: str) -> None:
        raise RescoringError(f"{path.name}: {reason}")

    if report.get("report_type") != "live_planned_agent_evaluation":
        refuse("not a live planned-agent evaluation report")
    if report.get("run_status") != "completed":
        refuse(f"run is not completed ({report.get('run_status')})")
    if report.get("evaluation_basis") != "independent_read_only_snapshot":
        refuse("not independently verified in a container")
    if report.get("forge_tree_dirty") is not False:
        refuse("produced from a dirty or unknown source tree")
    if report.get("dataset_version") != "m5-coding-2" or report.get("dataset_checksum") not in accepted:
        refuse("not an m5-coding-2 report with a recognised dataset checksum")
    if len(report.get("verification_image_digests") or []) != 1:
        refuse("must be verified on exactly one image digest")


def _local_image_digest(image: str) -> str:
    try:
        inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                                   capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Container runtime or local image unavailable") from exc
    if inspected.returncode != 0:
        raise RuntimeError("A locally available container image is required")
    return inspected.stdout.strip()


def _transition(v2: bool, v3: str) -> str:
    return f"{'pass' if v2 else 'fail'}->{'unverified' if v3 == 'unverified' else 'pass' if v3 == 'pass' else 'fail'}"


def _explanation(outcome: Any, v2_success: bool) -> list[str]:
    reasons = []
    if not (outcome.acceptance_passed and outcome.regression_passed):
        reasons.append("visible_checks_failed")
    if not outcome.scope_compliant:
        reasons.append("scope_violation")
    if outcome.behaviour_status == "failed":
        failed = sorted({check["category"] for check in outcome.hidden_checks if check["scored"] and check["status"] != "passed"})
        reasons.append("hidden_behaviour_failed:" + ",".join(failed))
    elif outcome.behaviour_status == "unverified":
        reasons.append("hidden_checks_unverified")
    if not v2_success and outcome.reference_match is False and outcome.behaviour_status == "passed":
        reasons.append("reference_mismatch_with_correct_behaviour")
    if outcome.behaviour_status == "passed" and not outcome.change_correct:
        reasons.append("no_change_rule_failed")
    return reasons


def rescore_reports(paths: list[Path], *, container_image: str = "forge-backend:latest", target_version: str = "m5-coding-3") -> dict[str, Any]:
    from forge.agent import behavioural

    if not paths:
        raise RescoringError("At least one source report is required")
    target = load_coding_dataset(target_version)
    if target.get("carried_from") != "m5-coding-2":
        raise RescoringError(f"{target_version} does not carry m5-coding-2 tasks")
    accepted = _v2_checksums()
    target_cases = {case["id"]: case for case in target["cases"]}
    source_cases = {case["id"]: case for case in load_coding_dataset("m5-coding-2")["cases"]}
    agent_fields = ("files", "request", "allowed_modifications", "forbidden_modifications", "acceptance_commands", "regression_commands")
    for task, case in source_cases.items():
        if any(target_cases[task][field] != case[field] for field in agent_fields):
            raise RescoringError(f"{task}: carried task differs between datasets")

    sources: list[dict[str, Any]] = []
    for path in paths:
        raw = Path(path).read_bytes()
        report = json.loads(raw)
        _validate_source(Path(path), report, accepted)
        sources.append({"path": Path(path), "sha256": hashlib.sha256(raw).hexdigest(), "report": report})
    digests = {source["report"]["verification_image_digests"][0] for source in sources}
    if len(digests) != 1:
        raise RescoringError("Sources were verified on different images: " + ", ".join(sorted(digests)))
    digest = digests.pop()
    local = _local_image_digest(container_image)
    if local != digest:
        raise RescoringError(f"{container_image} is {local}, but the sources were verified on {digest}")

    hidden = hidden_checks_for(target_version)
    pending: list[tuple[int, dict[str, Any], Any]] = []
    skipped: list[dict[str, Any]] = []
    for index, source in enumerate(sources):
        for result in source["report"].get("task_results", []):
            attempt = result.get("attempt") or {}
            task = attempt.get("task_id")
            independent = result.get("independent_outcome")
            if result.get("state") != "completed" or independent is None or not attempt.get("state_complete") or attempt.get("final_files") is None:
                skipped.append({"source": index, "task_id": task, "state": result.get("state"), "reason": "no completed independent verification"})
                continue
            pending.append((index, attempt, _task_outcome_from_checkpoint(independent)))

    hidden_results: list[Any] = []
    metadata_digests: set[str] = set()
    cleanup_failures: list[Any] = []
    size = behavioural.MAX_CONTAINER_BATCH
    for start in range(0, len(pending), size):
        chunk = pending[start:start + size]
        results, metadata = behavioural.run_hidden_checks_in_container_batch(
            [(attempt["final_files"], hidden[attempt["task_id"]]) for _, attempt, _ in chunk], base_image=digest)
        metadata_digests.add(metadata["image_digest"])
        cleanup_failures.extend(metadata["cleanup_failures"])
        hidden_results.extend(results)
    if metadata_digests - {digest}:
        raise RescoringError("Hidden checks ran on a different image")

    attempts: list[dict[str, Any]] = []
    for (index, attempt, v2), checks in zip(pending, hidden_results):
        v3 = apply_behavioural_scoring(target_cases[attempt["task_id"]], v2, checks)
        verdict = "unverified" if v3.behaviour_status == "unverified" else "pass" if v3.successful else "fail"
        attempts.append({
            "source": index, "task_id": attempt["task_id"],
            "v2_successful": v2.successful, "v3_verdict": verdict,
            "transition": _transition(v2.successful, verdict),
            "behaviour_status": v3.behaviour_status, "reference_match": v3.reference_match,
            "explanation": _explanation(v3, v2.successful),
            "hidden_checks": list(v3.hidden_checks),
        })

    groups: dict[tuple[str, str, str], list[int]] = {}
    for index, source in enumerate(sources):
        report = source["report"]
        groups.setdefault((report.get("forge_commit") or "unknown", report.get("provider") or "", report.get("model") or ""), []).append(index)

    def summarize(indices: list[int]) -> dict[str, Any]:
        selected = [item for item in attempts if item["source"] in indices]
        rounds = []
        for index in indices:
            items = [item for item in selected if item["source"] == index]
            rounds.append({"run_id": sources[index]["report"].get("run_id"), "tasks": len(items),
                           "v2_successes": sum(item["v2_successful"] for item in items),
                           "v3_successes": sum(item["v3_verdict"] == "pass" for item in items)})
        per_task: dict[str, dict[str, Any]] = {}
        for item in selected:
            row = per_task.setdefault(item["task_id"], {"attempts": 0, "v2_successes": 0, "v3_successes": 0, "unverified": 0, "transitions": {}})
            row["attempts"] += 1
            row["v2_successes"] += item["v2_successful"]
            row["v3_successes"] += item["v3_verdict"] == "pass"
            row["unverified"] += item["v3_verdict"] == "unverified"
            row["transitions"][item["transition"]] = row["transitions"].get(item["transition"], 0) + 1
        transitions: dict[str, int] = {}
        for item in selected:
            transitions[item["transition"]] = transitions.get(item["transition"], 0) + 1

        def spread(key: str) -> dict[str, Any]:
            values = [entry[key] for entry in rounds]
            return {"per_round": values, "min": min(values, default=None), "max": max(values, default=None),
                    "stdev": round(statistics.pstdev(values), 3) if values else None}

        return {
            "rounds": len(indices),
            "v2_task_success": _ratio(sum(item["v2_successful"] for item in selected), len(selected)),
            "v3_task_success": _ratio(sum(item["v3_verdict"] == "pass" for item in selected), len(selected)),
            "v3_unverified": sum(item["v3_verdict"] == "unverified" for item in selected),
            "transitions": dict(sorted(transitions.items())),
            "v2_successes_per_round": spread("v2_successes"),
            "v3_successes_per_round": spread("v3_successes"),
            "per_round": rounds,
            "per_task": dict(sorted(per_task.items())),
        }

    return {
        "report_type": "behavioural_rescoring",
        "target_dataset_version": target_version,
        "target_dataset_checksum": _dataset_checksum(target_version),
        "verification_image_digest": digest,
        "visible_check_evidence": "reused from each source report (independent, same image digest)",
        "hidden_check_cleanup_failures": cleanup_failures,
        "sources": [{
            "file": source["path"].name, "sha256": source["sha256"], "run_id": source["report"].get("run_id"),
            "provider": source["report"].get("provider"), "model": source["report"].get("model"),
            "forge_commit": source["report"].get("forge_commit"),
            "dataset_checksum": source["report"].get("dataset_checksum"),
            "dataset_encoding": accepted[source["report"]["dataset_checksum"]],
        } for source in sources],
        "groups": [{"forge_commit": key[0], "provider": key[1], "model": key[2], **summarize(indices)} for key, indices in groups.items()],
        "not_rescored": skipped,
        "attempts": attempts,
    }


def render_rescoring_report(report: dict[str, Any]) -> str:
    lines = [
        f"Behavioural re-scoring: m5-coding-2 attempts under {report['target_dataset_version']}",
        f"Verifier image: {report['verification_image_digest']} (visible checks reused; hidden checks run now)",
        f"Sources: {len(report['sources'])} report(s); not re-scored: {len(report['not_rescored'])}",
    ]
    for group in report["groups"]:
        v2, v3 = group["v2_task_success"], group["v3_task_success"]
        lines += [
            "",
            f"{group['provider']} / {group['model']} @ {group['forge_commit'][:7]} - {group['rounds']} round(s)",
            f"  Task success: m5-coding-2 method {v2['numerator']}/{v2['denominator']}; behavioural {v3['numerator']}/{v3['denominator']}"
            f"; unverified {group['v3_unverified']}",
            f"  Per round (v2 -> v3): " + ", ".join(f"{entry['v2_successes']}->{entry['v3_successes']}" for entry in group["per_round"]),
            "  Transitions: " + ", ".join(f"{key} {value}" for key, value in group["transitions"].items()),
        ]
        for task, row in group["per_task"].items():
            lines.append(f"    {task:30} v2 {row['v2_successes']}/{row['attempts']}  v3 {row['v3_successes']}/{row['attempts']}  "
                         + ", ".join(f"{key} {value}" for key, value in sorted(row["transitions"].items())))
    return "\n".join(lines)
