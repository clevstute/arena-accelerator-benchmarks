import ast
import hashlib
import inspect
import json
import math
import os
import sys
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import mean, median
from textwrap import dedent
from unittest.mock import patch


OUT = Path(__file__).resolve().parent
CRIUS = OUT / "crius-torch"
PROFILER = CRIUS / "crius/core/profiler.py"
TUNER_ENTRY = CRIUS / "scripts/bench_parallel_tuner.py"
WARMUP, TIMED, MICROBATCHES = 2, 5, 4
ACTIVATION_SHAPE = (256, 2, 4096)
ACTIVATION_ELEMENTS = math.prod(ACTIVATION_SHAPE)
TP_COUNTS = {"forward": 32, "backward": 36}
PP_ORDER = {
    0: "forward send forward exchange backward forward exchange backward forward exchange backward recv backward",
    1: "recv forward backward exchange forward backward exchange forward backward exchange forward backward send",
}
PP2_BRANCH = """\
        if num_stages == 2 and len(p2p_latencies) == 1:
            # Non-overlapping two-stage 1F1B exchanges.
            f0, b0 = stage_latencies[0][:2]
            f1, b1 = stage_latencies[1][:2]
            send_activation, send_gradient, exchange = p2p_latencies[0][:3]
            stage1_work = f1 + b1

            latency = f0 + send_activation
            if num_microbatches == 1:
                latency += stage1_work
            else:
                latency += max(f0, stage1_work) + exchange
                latency += (num_microbatches - 2) * (max(f0 + b0, stage1_work) + exchange)
                latency += max(b0, stage1_work)

            return latency + send_gradient + b0 + np.max(grad_sync_latencies)
"""


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def put(name, data):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def emit(suffix, data):
    print(f"TEST5_ASCEND_STAGE_PROBE_{suffix}", json.dumps(data, allow_nan=False), flush=True)


def sha256(name):
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def layout(row):
    return tuple(row["tp_pp_dp"]), tuple(row["stage_layers"])


def prepare():
    source = TUNER_ENTRY.read_text(encoding="utf-8")
    for old, new in (
        ('"after_nodes": ["contiguous"],', '"after_nodes": ["matmul"],'),
        ('"skip_first_n": 4,\n            "interval": 4,', '"skip_first_n": 0,\n            "interval": 2,'),
    ):
        if source.count(old) == 1 and new not in source:
            source = source.replace(old, new, 1)
        elif old in source or source.count(new) != 1:
            raise RuntimeError(f"Unrecognized TP rules in {TUNER_ENTRY}.")
    compile(source, str(TUNER_ENTRY), "exec")
    TUNER_ENTRY.write_text(source, encoding="utf-8")

    source = PROFILER.read_text(encoding="utf-8")
    method, = [node for item in ast.parse(source).body
               if isinstance(item, ast.ClassDef) and item.name == "CriusDistProfiler"
               for node in item.body if isinstance(node, ast.FunctionDef)
               and node.name == "_model_e2e_pipeline_latency_with_oom_check_1f1b_schedule"]
    branch = ast.parse(dedent(PP2_BRANCH)).body[0]
    if not any(ast.dump(node) == ast.dump(branch) for node in method.body):
        forward, = [node for node in method.body if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name) and node.test.id == "only_forward"]
        if any(isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(branch.test) for node in method.body):
            raise RuntimeError(f"Unrecognized two-stage 1F1B branch in {PROFILER}.")
        lines = source.splitlines(keepends=True)
        lines.insert(forward.end_lineno, "\n" + PP2_BRANCH)
        source = "".join(lines)
        compile(source, str(PROFILER), "exec")
        PROFILER.write_text(source, encoding="utf-8")
    put("source-sha256.json", {str(path.relative_to(CRIUS)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (TUNER_ENTRY, PROFILER)})


def run_tuner(tuner):
    if Path.cwd().resolve() != CRIUS or Path(inspect.getfile(tuner.CriusDistProfiler)).resolve() != PROFILER:
        raise RuntimeError(f"Expected the updated Ascend source at {CRIUS}.")
    try:
        tuner.main()
    except SystemExit as error:
        if error.code not in (None, 0):
            raise


def discover():
    import tune as tuner

    discovery = OUT / "discovery"
    with patch.dict(os.environ, {"ARENA_ASCEND_TEST5_OUTPUT": str(discovery)}):
        run_tuner(tuner)
    rows = read("discovery/candidates.json")
    plans = {}
    seen = set()
    for row in rows:
        case = row["case"]
        if case in seen:
            raise RuntimeError(f"Duplicate Ascend candidate name: {case}.")
        seen.add(case)
        if row["estimated_forward_backward_ms"] is not None:
            plan = {key: row[key] for key in ("case", "tp_pp_dp", "stage_layers", "partition_method")}
            plan.update(num_layers=4, sequence_length=256)
            plans[case] = plan
            put(f"probe-plan-{case}.json", plan)
    if not plans:
        raise RuntimeError("The Ascend planner returned no eligible candidates.")
    put("probe-plans.json", plans)
    emit("CANDIDATES", [{"case": row["case"], "tp_pp_dp": row["tp_pp_dp"],
                        "stage_layers": row["stage_layers"], "eligible": row["case"] in plans}
                       for row in rows])


class LocalWork:
    def wait(self):
        return True


def probe():
    import replay

    torch, dist = replay.torch, replay.dist

    class ProbeTrainer(replay.ReplayTrainer):
        def _init_forward_backward_func(self):
            super()._init_forward_backward_func()
            schedule = self.forward_backward_func
            scope = schedule.__globals__
            phase_wrappers = {f"{phase}_step": self.timed_phase(phase, scope[f"{phase}_step"])
                              for phase in ("forward", "backward")}

            @wraps(schedule)
            def observed(*args, **kwargs):
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(scope, phase_wrappers))
                    if self.is_pipeline:
                        config = replay.get_attr_wrapped_model(self.model[0], "config")
                        stack.enter_context(patch.object(config, "finalize_model_grads_func", None))
                        stack.enter_context(patch.object(dist, "batch_isend_irecv", self.synthetic_batch))
                    elif self.spans is not None:
                        reduce = dist.all_reduce

                        def count_activation(tensor, *args, **kwargs):
                            if (self.phase is not None and tensor.device == self.device
                                    and tensor.dtype == torch.float16 and tensor.numel() == ACTIVATION_ELEMENTS):
                                self.reductions[self.phase] += 1
                            return reduce(tensor, *args, **kwargs)

                        stack.enter_context(patch.object(dist, "all_reduce", count_activation))
                    return schedule(*args, **kwargs)

            self.forward_backward_func = observed

        def timed_phase(self, phase, fn):
            @wraps(fn)
            def timed(*args, **kwargs):
                if self.spans is None:
                    return fn(*args, **kwargs)
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                self.phase = phase
                self.order.append(phase)
                start.record()
                try:
                    return fn(*args, **kwargs)
                finally:
                    end.record()
                    self.spans[phase].append((start, end))
                    self.phase = None

            return timed

        def synthetic_batch(self, operations):
            directions = []
            for op in operations:
                tensor = op.tensor
                if (op.peer != 1 - self.rank or tuple(tensor.shape) != ACTIVATION_SHAPE
                        or tensor.dtype != torch.float16 or tensor.device != self.device):
                    raise RuntimeError(f"Invalid PP boundary on rank {self.rank}: {op}.")
                if op.op is dist.isend:
                    directions.append("send")
                elif op.op is dist.irecv:
                    directions.append("recv")
                    with torch.no_grad():
                        tensor.copy_(self.boundary_sample)
                else:
                    raise RuntimeError(f"Unexpected pipeline operation: {op.op}.")
            if self.spans is not None:
                kinds = {("send",): "send", ("recv",): "recv", ("recv", "send"): "exchange"}
                self.order.append(kinds[tuple(sorted(directions))])
            return [LocalWork() for _ in operations]

        def train_step(self):
            self.phase = None
            self.order = []
            self.reductions = Counter()
            self.spans = {"forward": [], "backward": []} if self.step_index >= WARMUP else None
            result = super().train_step()
            if self.spans is not None:
                torch.npu.synchronize()
                data = {phase: [start.elapsed_time(end) for start, end in events]
                        for phase, events in self.spans.items()}
                if any(len(values) != MICROBATCHES or any(not 0 < ms < math.inf for ms in values)
                       for values in data.values()):
                    raise RuntimeError(f"Invalid microbatch timings on rank {self.rank}: {data}.")
                if self.is_pipeline and self.order != PP_ORDER[self.rank].split():
                    raise RuntimeError(f"Unexpected synchronous PP2 schedule on rank {self.rank}: {self.order}.")
                if not self.is_pipeline and self.reductions != TP_COUNTS:
                    raise RuntimeError(f"Unexpected TP2 activation reductions on rank {self.rank}: {self.reductions}.")
                self.steps.append({**data, "order": self.order, "activation_reductions": dict(self.reductions)})
            self.step_index += 1
            self.spans = None
            return result

        def train(self, metric_types=()):
            model = self.check_workload()
            case = self.run.label
            if ((self.run.degrees, tuple(self.run.stage_layers)) != layout(read(f"probe-plan-{case}.json"))
                    or self.run.steps != WARMUP + TIMED or dist.get_world_size() != 2):
                raise RuntimeError(f"Unexpected stage probe plan for {case}.")
            self.rank = dist.get_rank()
            stage = replay.parallel_state.get_pipeline_model_parallel_rank()
            self.device = next(model.parameters()).device
            self.is_pipeline = self.run.degrees[1] == 2
            self.step_index, self.steps, self.spans = 0, [], None
            if self.is_pipeline:
                config = replay.get_attr_wrapped_model(self.model[0], "config")
                if not config.batch_p2p_sync:
                    raise RuntimeError("The probe requires synchronous batched PP2 exchanges.")
                bound = 0.02 if self.rank == 0 else 0.10
                with torch.no_grad():
                    self.boundary_sample = torch.empty(ACTIVATION_SHAPE, device=self.device, dtype=torch.float16)
                    self.boundary_sample.uniform_(-bound, bound)

            weights = replay.WeightSamples(self.optimizer, model)
            first = replay.cpu_weights(weights.snapshot())
            skipped = 0

            def skip_update(*args, **kwargs):
                nonlocal skipped
                skipped += 1

            with patch.object(self.optimizer.optimizer, "step", skip_update):
                losses, metrics = super().train(metric_types=["train_step"])

            last = replay.cpu_weights(weights.snapshot())
            unchanged = all(torch.equal(a, b) for old, new in zip(first, last, strict=True)
                            for a, b in zip(old, new, strict=True))
            if model.post_process:
                valid_losses = all(step is not None and len(step) == MICROBATCHES
                                   and all(math.isfinite(row["lm loss"].item()) for row in step)
                                   for step in losses)
            else:
                valid_losses = all(step is None for step in losses)
            if (skipped != WARMUP + TIMED or self.step_index != skipped or len(losses) != skipped
                    or len(self.steps) != TIMED or not unchanged or not valid_losses):
                raise RuntimeError(f"Rank {self.rank} failed the frozen-weight probe checks.")
            put(f"probe-{case}-rank{self.rank}.json", {"case": case, "rank": self.rank, "stage": stage,
                "steps": self.steps, "skipped_weight_updates": skipped, "sampled_weight_unchanged": unchanged})
            emit("RANK", {"case": case, "rank": self.rank, "stage": stage, "skipped_weight_updates": skipped,
                "backward_ms_per_microbatch_by_step": [mean(step["backward"]) for step in self.steps]})
            return losses, metrics

    with patch.object(replay, "TimedTrainer", ProbeTrainer):
        replay.main()


def prices():
    rows = {}
    for case, plan in read("probe-plans.json").items():
        tp, pp, _ = plan["tp_pp_dp"]
        rows[case] = []
        for stage in range(pp):
            ranks = range(stage * tp, (stage + 1) * tp)
            data = {rank: read(f"probe-{case}-rank{rank}.json") for rank in ranks}
            if any((row["case"], row["stage"], row["rank"]) != (case, stage, rank)
                   or not row["sampled_weight_unchanged"] or row["skipped_weight_updates"] != WARMUP + TIMED
                   or len(row["steps"]) != TIMED for rank, row in data.items()):
                raise RuntimeError(f"Incomplete stage timings for {case} stage {stage}.")
            samples = [mean(max(row["steps"][step]["backward"][mb] for row in data.values())
                            for mb in range(MICROBATCHES)) for step in range(TIMED)]
            if any(not 0 < ms < math.inf for ms in samples):
                raise RuntimeError(f"Invalid stage prices for {case} stage {stage}: {samples}.")
            rows[case].append({"stage": stage, "backward_ms_per_microbatch": median(samples),
                               "per_step_backward_ms_per_microbatch": samples})
    put("stage-probe-prices.json", rows)
    emit("PRICES", rows)


def shape_dims(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from shape_dims(item)
    else:
        yield int(value)


def score():
    import tune as tuner

    profiler = tuner.CriusDistProfiler
    native_model = profiler._model_e2e_pipeline_latency_with_oom_check
    native_profile = profiler.profile
    plans = read("probe-plans.json")
    price_rows = read("stage-probe-prices.json")
    case_by_layout = {layout(plan): case for case, plan in plans.items()}
    scored_inputs = {}

    def checked_profile(self, *args, **kwargs):
        result = native_profile(self, *args, **kwargs)
        if kwargs["parallelism_plan"].tensor_parallel_degree == 2:
            counts = {}
            for phase, key in (("forward", "graph"), ("backward", "bw_graph")):
                counts[phase] = MICROBATCHES * sum(
                    node.layer_type == "all_reduce" and getattr(node, "node_parallelism", None) == "tp"
                    and math.prod(shape_dims(node.input_shapes)) == ACTIVATION_ELEMENTS
                    for node in kwargs[key].nodes
                )
            if counts != TP_COUNTS:
                raise RuntimeError(f"TP2 graph reductions differ from the stage probe: {counts}.")
            emit("GRAPH_COUNTS", counts)
        return result

    def stage_probe_score(self, stages, grad_sync, p2p, parallelism_plan, only_forward=False):
        if only_forward:
            return native_model(self, stages, grad_sync, p2p, parallelism_plan, only_forward)
        key = tuner.layout_key(parallelism_plan)
        if key not in case_by_layout:
            raise RuntimeError(f"The updated tuner produced an unprobed candidate: {key}.")
        case = case_by_layout[key]
        pp = parallelism_plan.pipeline_parallel_degree
        if (parallelism_plan.pipeline_type != "1f1b" or parallelism_plan.num_microbatches != MICROBATCHES
                or parallelism_plan.pipeline_overlap_p2p_comm or len(stages) != pp
                or len(grad_sync) != len(stages) or any(grad_sync)):
            raise RuntimeError(f"Unexpected schedule or DP gradient synchronization for {case}.")
        # The Ascend adapter adds the independent vocabulary cost to TP2's forward input.
        adjusted = [[float(row[0]), price["backward_ms_per_microbatch"]]
                    for row, price in zip(stages, price_rows[case], strict=True)]
        p2p_data = [[float(ms) for ms in row] for row in p2p]
        if len(p2p_data) != pp - 1 or any(len(row) != 3 or any(not 0 < ms < math.inf for ms in row)
                                         for row in p2p_data):
            raise RuntimeError(f"Invalid HCCL P2P profile for {case}: {p2p_data}.")
        result = native_model(self, adjusted, grad_sync, p2p, parallelism_plan, only_forward)
        scored_inputs[case] = {"stage_inputs_ms": adjusted, "p2p_ms": p2p_data,
            "original_backward_ms": [float(row[1]) for row in stages], "estimate_ms": float(result)}
        return result

    with (
        patch.object(profiler, "profile", checked_profile),
        patch.object(profiler, "_model_e2e_pipeline_latency_with_oom_check", stage_probe_score),
    ):
        run_tuner(tuner)

    candidates = {row["case"]: row for row in read("candidates.json")
                  if row["estimated_forward_backward_ms"] is not None}
    if candidates.keys() != plans.keys() or scored_inputs.keys() != plans.keys():
        raise RuntimeError(f"The scored candidates {list(candidates)} differ from the probed layouts {list(plans)}.")
    selected = read("selection.json")["after_vocab"]["case"]
    estimates = {}
    for case, row in candidates.items():
        ms = row["estimated_forward_backward_ms"]
        if (layout(row) != layout(plans[case]) or not 0 < ms < math.inf
                or not math.isclose(ms, scored_inputs[case]["estimate_ms"], rel_tol=1e-7)):
            raise RuntimeError(f"Invalid score for {case}: {row}.")
        estimates[case] = ms
        put(f"replay-plan-{case}.json", {**plans[case], **row})
    if selected not in estimates or not math.isclose(estimates[selected], min(estimates.values()), rel_tol=1e-7):
        raise RuntimeError(f"Arena selection disagrees with the scores: {estimates}.")
    decision = {"selected_before_training": selected, "forward_backward_ms": estimates,
                "price_sha256": sha256("stage-probe-prices.json"), "scored_inputs": scored_inputs,
                "candidate_layouts": {case: {key: plan[key] for key in ("tp_pp_dp", "stage_layers")}
                                      for case, plan in plans.items()}}
    put("stage-probe-selection.json", decision)
    emit("SELECTION", decision)


def report():
    from compare import check_result

    decision = read("stage-probe-selection.json")
    if sha256("stage-probe-prices.json") != decision["price_sha256"]:
        raise RuntimeError("Stage prices changed after the pre-training decision.")
    measured = {}
    for case, plan in read("probe-plans.json").items():
        row = read(f"replay-{case}.json")
        check_result(row, case, 1, plan)
        step = mean(row["step_seconds"])
        measured[case] = {"forward_backward_ms": 1000 * mean(row["forward_backward_seconds"]),
            "full_step_ms": 1000 * step, "tokens_per_second": row["tokens_per_step"] / step,
            "verified_optimizer_updates_per_rank": row["optimizer_updates"]}
    predicted = decision["forward_backward_ms"]
    measured_best = min(measured, key=lambda case: measured[case]["forward_backward_ms"])
    result = {**decision, "transport": "native_hccl", "measured": measured,
              "measured_forward_backward_winner": measured_best,
              "measured_full_step_winner": min(measured, key=lambda case: measured[case]["full_step_ms"]),
              "ranking_matches": measured_best == decision["selected_before_training"]}
    if {"pp2_auto", "tp2"} <= predicted.keys():
        result["pp2_minus_tp2_estimated_ms"] = predicted["pp2_auto"] - predicted["tp2"]
        result["pp2_minus_tp2_measured_ms"] = (measured["pp2_auto"]["forward_backward_ms"]
                                               - measured["tp2"]["forward_backward_ms"])
    put("stage-probe-result.json", result)
    emit("SELECTION_RESULT", result)


if __name__ == "__main__":
    action = sys.argv.pop(1)
    if action == "cases":
        print(*read("probe-plans.json"))
    else:
        {"prepare": prepare, "discover": discover, "probe": probe,
         "prices": prices, "score": score, "report": report}[action]()
