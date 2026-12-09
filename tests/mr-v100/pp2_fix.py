#!/usr/bin/env python3
"""Verify a two-stage 1F1B cost-model patch with saved MR-V100 TEST5 inputs."""

import argparse
import ast
import difflib
import json
import math
import textwrap
from pathlib import Path
from types import SimpleNamespace


METHOD = "_model_e2e_pipeline_latency_with_oom_check_1f1b_schedule"
RELATIVE_SOURCE = Path("crius-torch/crius/core/profiler.py")
LAST_STAGE_TERM = "num_microbatches * (stage_latencies[-1][0] + stage_latencies[-1][1])"
PP2_CONDITION = "num_stages == 2 and len(p2p_latencies) == 1"
PATCH_CODE = """\
        if num_stages == 2 and len(p2p_latencies) == 1:
            # Model the non-overlapping two-stage 1F1B exchange sequence.
            # The first exchange is forward-only, the middle exchanges
            # carry an activation and a gradient, and the last is backward-only.
            f0, b0 = stage_latencies[0][:2]
            f1, b1 = stage_latencies[1][:2]
            send_activation, send_gradient, exchange = p2p_latencies[0][:3]
            stage1_work = f1 + b1

            latency = f0 + send_activation
            if num_microbatches == 1:
                latency += stage1_work
            else:
                # Stage 0 can do one extra forward before it needs gradient 0.
                latency += max(f0, stage1_work) + exchange
                latency += (num_microbatches - 2) * (max(f0 + b0, stage1_work) + exchange)
                # After the final bidirectional exchange, stage 0 can do
                # its penultimate backward while stage 1 handles the last batch.
                latency += max(b0, stage1_work)

            return latency + send_gradient + b0 + np.max(grad_sync_latencies)

"""
LAYOUTS = {"tp2": (4,), "pp2_auto": (3, 1)}
EXPECTED_P2P_CONFIG = {
    "batch_p2p_comm": True, "batch_p2p_sync": True, "overlap_p2p_comm": False,
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)


def method_node(source):
    matches = [
        node for item in ast.parse(source).body if isinstance(item, ast.ClassDef) and item.name == "CriusDistProfiler"
        for node in item.body if isinstance(node, ast.FunctionDef) and node.name == METHOD
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one original {METHOD} in CriusDistProfiler, found {len(matches)}.")
    return matches[0]


def patch_source(source):
    node = method_node(source)
    branches = [item for item in node.body if isinstance(item, ast.If)]
    single_forward = [item for item in branches if isinstance(item.test, ast.Name) and item.test.id == "only_forward"]
    homogeneous = [item for item in branches if isinstance(item.test, ast.Name) and item.test.id == "homo_p2p_latency"]
    if len(single_forward) != 1 or len(homogeneous) != 1 or single_forward[0].lineno >= homogeneous[0].lineno:
        raise ValueError("Expected a forward-only branch followed by the homogeneous P2P branch.")

    patch_guard = ast.dump(ast.parse(PP2_CONDITION, mode="eval").body)
    if any(ast.dump(item.test) == patch_guard for item in branches):
        raise ValueError("The PP2 timing branch has already been inserted.")
    assignments = [item.value for item in homogeneous[0].body if isinstance(item, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "steady_latency" for target in item.targets)]
    expected_term = ast.dump(ast.parse(LAST_STAGE_TERM, mode="eval").body)
    if len(assignments) != 1 or not any(ast.dump(term) == expected_term for term in ast.walk(assignments[0])):
        raise ValueError("The homogeneous P2P branch does not multiply the last stage time by the microbatch count.")

    lines = source.splitlines(keepends=True)
    forward = single_forward[0]
    first_line = lines[forward.lineno - 1]
    indent = first_line[:len(first_line) - len(first_line.lstrip())]
    lines.insert(forward.end_lineno, "\n" + textwrap.indent(textwrap.dedent(PATCH_CODE), indent))
    result = "".join(lines)
    method_node(result)
    return result


def load_estimator(source):
    snippet = textwrap.dedent(ast.get_source_segment(source, method_node(source), padded=True))
    # The saved function only needs NumPy sum/max for Python sequences.
    namespace = {"np": SimpleNamespace(sum=sum, max=max), "global_configs": SimpleNamespace(num_nodes=1)}
    exec(compile("from __future__ import annotations\n" + snippet, "<saved Arena 1F1B estimator>", "exec"), namespace)
    return namespace[METHOD]


def verify_schedule(stage_dir):
    expected = {
        0: ["forward", "send", "forward", "exchange", "backward", "forward",
            "exchange", "backward", "forward", "exchange", "backward", "recv", "backward"],
        1: ["recv", "forward", "backward", "exchange", "forward", "backward",
            "exchange", "forward", "backward", "exchange", "forward", "backward", "send"],
    }
    for rank, target in expected.items():
        trace = read(stage_dir / f"trace-pp2_auto-rank{rank}.json")
        if (trace["rank"], trace["stage"]) != (rank, rank) or trace["config"] != EXPECTED_P2P_CONFIG:
            raise ValueError(f"Unexpected PP2 rank mapping or communication configuration on rank {rank}.")
        if len(trace["steps"]) != 5:
            raise ValueError(f"Expected five recorded steps on rank {rank}.")
        for step, events in enumerate(trace["steps"], 1):
            sequence = []
            for event in sorted(events, key=lambda row: row["host_start_ns"]):
                name = event["name"]
                if name in {"forward", "backward"}:
                    sequence.append(name)
                elif name == "p2p_submit":
                    ops = event["operations"]
                    if any(op["peer"] != 1 - rank for op in ops):
                        raise ValueError(f"Unexpected submit peer on rank {rank}, step {step}.")
                    ops = sorted(op["op"] for op in ops)
                    kind = {("isend",): "send", ("irecv",): "recv", ("irecv", "isend"): "exchange"}
                    if tuple(ops) not in kind:
                        raise ValueError(f"Unexpected P2P batch {ops} on rank {rank}, step {step}.")
                    sequence.append(kind[tuple(ops)])
            if sequence != target:
                raise ValueError(f"Unexpected 1F1B operation sequence on rank {rank}, step {step}: {sequence}")


def evaluate(original, patched, stage_dir, ab_dir):
    verify_schedule(stage_dir)
    inputs = read(ab_dir / "stage-input-ab-inputs.json")
    previous = read(ab_dir / "stage-input-ab-summary.json")
    cases = {}
    for case, layers in LAYOUTS.items():
        diagnosis = read(stage_dir / f"diagnosis-{case}.json")
        saved_model = inputs[case]["baseline_model"]
        if diagnosis["stage_layers"] != list(layers) or saved_model != diagnosis["estimator_stage_inputs"]:
            raise ValueError(f"The stage-input A/B and diagnosis disagree for {case}.")
        saved = previous["cases"][case]
        p2p = saved_model["p2p_input"]
        grad_sync = saved_model["grad_sync_input"]
        plan = SimpleNamespace(num_microbatches=4, pipeline_parallel_degree=len(layers),
                               pipeline_overlap_p2p_comm=saved_model["overlap_p2p"])
        if plan.pipeline_overlap_p2p_comm or len(p2p) != len(layers) - 1:
            raise ValueError(f"Unexpected P2P model inputs for {case}.")
        rows = {}
        variants = {"original_graph": saved_model["stage_inputs"], **saved["variant_stage_inputs_ms"]}
        references = {"original_graph": saved_model["score_ms"], **saved["estimates_ms"]}
        for name, stages in variants.items():
            before = float(original(None, stages, grad_sync, p2p, plan))
            if not close(before, references[name]):
                raise ValueError(f"Original estimate for {case}/{name} differs from the saved score: {before}.")
            after = float(patched(None, stages, grad_sync, p2p, plan))
            if len(layers) == 2 and after + 1e-6 < 4 * max(sum(pair[:2]) for pair in stages):
                raise ValueError(f"Patched score for {case}/{name} is below the single-stage work bound.")
            if len(layers) == 1 and not close(before, after):
                raise ValueError(f"Patched score changed the one-stage {name} result.")
            rows[name] = {"before_ms": before, "after_ms": after}
        cases[case] = rows
    observed_gap = previous["measured_pp2_minus_tp2_ms"]
    comparison = {}
    for name in cases["tp2"]:
        tp2, pp2 = (cases[case][name] for case in LAYOUTS)
        before, after = (pp2[key] - tp2[key] for key in ("before_ms", "after_ms"))
        comparison[name] = {"before_pp2_minus_tp2_ms": before, "after_pp2_minus_tp2_ms": after,
                            "after_gap_abs_error_ms": abs(after - observed_gap),
                            "after_winner": "tp2" if after > 0 else "pp2_auto" if after < 0 else "tie"}
    return {"cases": cases, "comparison": comparison, "measured_pp2_minus_tp2_ms": observed_gap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--ab-dir", type=Path, help="Completed stage-input A/B output directory")
    parser.add_argument("--patch-out", type=Path, help="Write a unified diff to a new file")
    args = parser.parse_args()
    ab_dir = args.ab_dir
    if ab_dir is None:
        summary = max(Path.home().glob("arena-iluvatar-test5-stage-input-ab.*/stage-input-ab-summary.json"),
                      key=lambda path: path.stat().st_mtime_ns, default=None)
        if summary is None:
            parser.error("Provide the completed stage-input A/B directory with --ab-dir.")
        ab_dir = summary.parent

    try:
        root = Path((args.stage_dir / "source-directory.txt").read_text(encoding="utf-8").strip())
        source = (root / RELATIVE_SOURCE).read_text(encoding="utf-8")
        patched = patch_source(source)
        result = evaluate(load_estimator(source), load_estimator(patched), args.stage_dir, ab_dir)
        result.update(original_source=str(root / RELATIVE_SOURCE), stage_input_ab_dir=str(ab_dir))
        if args.patch_out is not None:
            diff = difflib.unified_diff(source.splitlines(keepends=True), patched.splitlines(keepends=True),
                                        fromfile=f"a/{RELATIVE_SOURCE}", tofile=f"b/{RELATIVE_SOURCE}")
            with args.patch_out.open("x", encoding="utf-8") as stream:
                stream.writelines(diff)
            result["patch_path"] = str(args.patch_out.resolve())
        print("TEST5_MR_PP2_1F1B_FIX_RESULT", json.dumps(result, allow_nan=False), flush=True)
    except (OSError, KeyError, SyntaxError, ValueError) as exc:
        parser.exit(1, f"PP2 1F1B audit error: {exc}\n")


if __name__ == "__main__":
    main()
