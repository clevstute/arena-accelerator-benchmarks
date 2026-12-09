import ast
import hashlib
import inspect
import json
import math
import os
import runpy
import sys
import textwrap
from collections import Counter
from contextlib import ExitStack
from functools import partial, wraps
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch


OUT = Path(__file__).resolve().parent
PLANS = {"tp2": ((2, 1, 1), (4,)), "pp2_auto": ((1, 2, 1), (3, 1))}
STAGE_RANKS = {"tp2": ((0, 1),), "pp2_auto": ((0,), (1,))}
WARMUP = 2
TIMED = 5
MICROBATCHES = 4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put(name, data):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def emit(tag, data):
    print(tag, json.dumps(data, allow_nan=False), flush=True)


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-6)


def prepare(stage_dir):
    helper = runpy.run_path(str(OUT / "pp2_fix.py"))
    helper["verify_schedule"](stage_dir)
    baselines = {}
    for case, (degrees, layers) in PLANS.items():
        diagnosis = read(stage_dir / f"diagnosis-{case}.json")
        if diagnosis["stage_layers"] != list(layers):
            raise ValueError(f"Stage diagnosis uses a different split for {case}.")
        baselines[case] = diagnosis["estimator_stage_inputs"]
        put(f"probe-plan-{case}.json",
            {"case": case, "tp_pp_dp": degrees, "stage_layers": layers, "sequence_length": 256})
    put("probe-baselines.json", baselines)

    path = OUT / "arena_mr_vocab_tune.py"
    source = path.read_text(encoding="utf-8")
    old = '{"tp2", "pp2_uniform"}.issubset(by_case)'
    if source.count(old) != 1:
        raise ValueError("Cannot locate the two-layout coverage check in the saved tuner.")
    source = source.replace(old, '{"tp2", "pp2_auto"}.issubset(by_case)')
    source = source.replace("The TP=2 and uniform PP=2 candidates", "The TP2 [4] and PP2 [3,1] candidates")
    path.write_text(source, encoding="utf-8")


class LocalWork:
    def wait(self):
        return True


def synthetic_batch(torch, dist, rank, counter, receive_cache, operations):
    counter["batches"] += 1
    for op in operations:
        if op.peer != 1 - rank:
            raise RuntimeError(f"Unexpected pipeline peer on rank {rank}: {op.peer}.")
        if op.op is dist.isend:
            counter["send"] += 1
        elif op.op is dist.irecv:
            counter["recv"] += 1
            tensor = op.tensor
            key = (tuple(tensor.shape), tensor.dtype, tensor.device)
            with torch.no_grad():
                if key not in receive_cache:
                    bound = 0.02 if rank == 0 else 0.1
                    receive_cache[key] = torch.empty_like(tensor).uniform_(-bound, bound)
                tensor.copy_(receive_cache[key])
        else:
            raise RuntimeError(f"Unexpected pipeline operation: {op.op}.")
    return [LocalWork() for _ in operations]


def probe():
    import torch
    import torch.distributed as dist
    from megatron.core.pipeline_parallel import schedules
    import arena_mr_vocab_train as bench

    rank = int(os.environ["RANK"])

    class StageProbeTrainer(bench.ReplayTrainer):
        spans = None
        phase = None

        def _init_forward_backward_func(self, *args, **kwargs):
            super()._init_forward_backward_func(*args, **kwargs)
            schedule = self.forward_backward_func
            native = inspect.unwrap(schedule)
            while isinstance(native, partial):
                native = inspect.unwrap(native.func)
            namespace = getattr(native, "__globals__", {})
            phases = {"forward_step": "forward", "backward_step": "backward"}
            if not all(callable(namespace.get(name)) for name in phases):
                namespace = vars(schedules)
            phases = {name: self.timed_phase(phase, namespace[name]) for name, phase in phases.items()}
            is_pipeline = self.run.degrees[1] == 2
            reduce = bench.layers._reduce
            all_reduce = dist.all_reduce

            def record_reduce(*args, **kwargs):
                if self.phase == "backward":
                    self.counters["tp_backward_reductions"] += 1
                return reduce(*args, **kwargs)

            def record_collective(*args, **kwargs):
                if self.phase == "backward":
                    self.counters["tp_backward_all_reduces"] += 1
                return all_reduce(*args, **kwargs)

            def local_batch(ops):
                return synthetic_batch(torch, dist, rank, self.counters, self.receive_cache, ops)

            @wraps(schedule)
            def observed(*args, **kwargs):
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(namespace, phases))
                    if is_pipeline:
                        stack.enter_context(patch.object(dist, "batch_isend_irecv", local_batch))
                    else:
                        stack.enter_context(patch.object(bench.layers, "_reduce", record_reduce))
                        stack.enter_context(patch.object(dist, "all_reduce", record_collective))
                    return schedule(*args, **kwargs)

            self.forward_backward_func = observed

        def timed_phase(self, phase, fn):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                if self.spans is None:
                    return fn(*args, **kwargs)
                start = torch.cuda.Event(enable_timing=True)
                finish = torch.cuda.Event(enable_timing=True)
                self.phase = phase
                start.record()
                try:
                    return fn(*args, **kwargs)
                finally:
                    finish.record()
                    self.spans[phase].append((start, finish))
                    self.phase = None
            return wrapped

        def train_step(self):
            self.counters = Counter()
            self.spans = None if self.step_index < WARMUP else {"forward": [], "backward": []}
            result = super().train_step()
            if self.spans is not None:
                torch.cuda.synchronize()
                data = {phase: [start.elapsed_time(end) for start, end in events]
                        for phase, events in self.spans.items()}
                if any(len(row) != MICROBATCHES or any(not 0 < value < math.inf for value in row)
                       for row in data.values()):
                    raise RuntimeError(f"Rank {rank} expected four valid microbatch timings in each phase.")
                if self.run.degrees[1] == 2:
                    if self.counters != {"batches": 5, "send": 4, "recv": 4}:
                        raise RuntimeError(f"Unexpected PP2 synthetic boundary operations on rank {rank}: {self.counters}")
                elif not (self.counters["tp_backward_reductions"] or self.counters["tp_backward_all_reduces"]):
                    raise RuntimeError(f"Rank {rank} observed no TP backward reductions.")
                self.probe_steps.append({**data, "counters": dict(self.counters)})
            self.step_index += 1
            self.spans = None
            return result

        def train(self, metric_types=()):
            model = self.check_workload()
            case = self.run.label
            if (self.run.degrees, tuple(self.run.stage_layers)) != PLANS[case]:
                raise ValueError(f"Wrong training/execution plan for stage probe {case}.")
            stage = bench.parallel_state.get_pipeline_model_parallel_rank()
            self.step_index, self.phase = 0, None
            self.receive_cache, self.probe_steps = {}, []
            weight_samples = bench.WeightSamples(self.optimizer, model)
            initial = bench.cpu_weights(weight_samples.snapshot())
            skips = 0

            def no_weight_update(*args, **kwargs):
                nonlocal skips
                skips += 1

            with ExitStack() as stack:
                stack.enter_context(patch.object(self.optimizer.optimizer, "step", no_weight_update))
                if self.run.degrees[1] == 2:
                    native_config = bench.get_attr_wrapped_model(self.model[0], "config")
                    for config in {id(item): item for item in (self.megatron_config, native_config)}.values():
                        if hasattr(config, "finalize_model_grads_func"):
                            stack.enter_context(patch.object(config, "finalize_model_grads_func", None))
                result = super().train(metric_types=["train_step"])

            final = bench.cpu_weights(weight_samples.snapshot())
            unchanged = all(torch.equal(a, b) for pair_a, pair_b in zip(initial, final, strict=True)
                            for a, b in zip(pair_a, pair_b, strict=True))
            losses, _ = result
            valid_losses = (
                len(losses) == WARMUP + TIMED and all(
                    step is not None and len(step) == MICROBATCHES
                    and all(math.isfinite(row["lm loss"].item()) for row in step)
                    for step in losses
                ) if model.post_process else len(losses) == WARMUP + TIMED and all(step is None for step in losses)
            )
            if (self.step_index != WARMUP + TIMED or len(self.probe_steps) != TIMED or skips != self.step_index
                    or not unchanged or not valid_losses):
                raise RuntimeError(f"Stage probe failed its step, loss, or frozen-weight check on rank {rank}.")
            sample = {"case": case, "rank": rank, "stage": stage, "skipped_weight_updates": skips,
                      "sampled_weights_unchanged": unchanged, "steps": self.probe_steps}
            put(f"probe-{case}-rank{rank}.json", sample)
            emit("TEST5_MR_STAGE_PROBE_RANK", {"case": case, "rank": rank, "stage": stage,
                 "bw_ms_per_microbatch_by_step": [mean(step["backward"]) for step in self.probe_steps],
                 "weight_updates_skipped": skips})
            return result

    with patch.object(bench, "TimedTrainer", StageProbeTrainer):
        bench.main()


def prices():
    rows = {}
    for case, stages in STAGE_RANKS.items():
        rows[case] = []
        for stage, ranks in enumerate(stages):
            data = {rank: read(OUT / f"probe-{case}-rank{rank}.json") for rank in ranks}
            if any((row["case"], row["stage"], row["rank"]) != (case, stage, rank)
                   or not row["sampled_weights_unchanged"] or len(row["steps"]) != TIMED
                   for rank, row in data.items()):
                raise ValueError(f"Missing verified stage measurements for {case} stage {stage}.")
            samples = [mean(max(row["steps"][step]["backward"][mb] for row in data.values())
                            for mb in range(MICROBATCHES)) for step in range(TIMED)]
            rows[case].append({"stage": stage, "backward_ms_per_microbatch": median(samples),
                               "per_step_backward_ms_per_microbatch": samples})
    put("stage-probe-prices.json", rows)
    emit("TEST5_MR_STAGE_PROBE_PRICES", rows)


def require_patched_schedule(native):
    helper = runpy.run_path(str(OUT / "pp2_fix.py"))
    source = Path(native.__code__.co_filename).read_text(encoding="utf-8")
    expected_branch = ast.parse(textwrap.dedent(helper["PATCH_CODE"])).body[0]
    if not any(ast.dump(item) == ast.dump(expected_branch)
               for item in helper["method_node"](source).body):
        raise RuntimeError("Crius profiler.py is missing the two-stage 1F1B branch.")


def score():
    import arena_mr_vocab_tune as tuner

    measured_prices = read(OUT / "stage-probe-prices.json")
    baselines = read(OUT / "probe-baselines.json")
    case_by_layout = {layout: case for case, layout in PLANS.items()}
    profiler = tuner.CriusDistProfiler
    method_name = "_model_e2e_pipeline_latency_with_oom_check_1f1b_schedule"
    native = profiler._model_e2e_pipeline_latency_with_oom_check
    require_patched_schedule(getattr(profiler, method_name))
    native_include = tuner.include_even_partitions

    def covered_plans(*args, **kwargs):
        return [plan for plan in native_include(*args, **kwargs) if tuner.layout_key(plan) in case_by_layout]

    def scored(self, stages, grad_sync, p2p, plan, only_forward=False):
        case = case_by_layout.get(tuner.layout_key(plan))
        if only_forward or case is None:
            return native(self, stages, grad_sync, p2p, plan, only_forward)
        baseline = baselines[case]
        if (plan.num_microbatches != MICROBATCHES or plan.pipeline_overlap_p2p_comm
                or len(stages) != len(baseline["stage_inputs"])
                or any(not close(a[1], b[1]) for a, b in zip(stages, baseline["stage_inputs"]))
                or [list(row) for row in p2p] != baseline["p2p_input"]):
            raise ValueError(f"Tuner generated a different workload for {case}.")
        inputs = [[float(row[0]), price["backward_ms_per_microbatch"]]
                  for row, price in zip(stages, measured_prices[case], strict=True)]
        return native(self, inputs, grad_sync, p2p, plan, only_forward)

    with ExitStack() as stack:
        stack.enter_context(patch.object(profiler, "_model_e2e_pipeline_latency_with_oom_check", scored))
        stack.enter_context(patch.object(tuner, "include_even_partitions", covered_plans))
        runpy.run_path(str(OUT / "verify_rule_scores.py"), run_name="__main__")
    candidates = {row["case"]: row for row in read(OUT / "candidates.json")}
    if set(candidates) != set(PLANS):
        raise ValueError(f"Expected the two stage-profiled plans, got {list(candidates)}.")
    pick = read(OUT / "selection.json")["after_vocab"]["case"]
    estimates = {}
    for case, (degrees, layers) in PLANS.items():
        row = candidates[case]
        cost = row["estimated_forward_backward_ms"]
        if (tuple(row["tp_pp_dp"]) != degrees or tuple(row["stage_layers"]) != layers
                or cost is None or not 0 < cost < math.inf):
            raise ValueError(f"Invalid candidate {case}: {row}.")
        estimates[case] = cost
        put(f"replay-plan-{case}.json", {**row, "sequence_length": 256})
    if pick not in estimates or not close(estimates[pick], min(estimates.values())):
        raise ValueError("Arena selection disagrees with the score order.")
    result = {"selected_before_training": pick, "forward_backward_ms": estimates,
              "price_sha256": hashlib.sha256((OUT / "stage-probe-prices.json").read_bytes()).hexdigest()}
    put("stage-probe-selection.json", result)
    emit("TEST5_MR_STAGE_PROBE_SELECTION", result)


def report():
    decision = read(OUT / "stage-probe-selection.json")
    prices_hash = hashlib.sha256((OUT / "stage-probe-prices.json").read_bytes()).hexdigest()
    if prices_hash != decision["price_sha256"]:
        raise ValueError("Stage prices changed after the pre-training decision.")
    measured = {}
    for case, (degrees, layers) in PLANS.items():
        replay = read(OUT / f"replay-{case}.json")
        fb, full = replay["forward_backward_seconds"], replay["step_seconds"]
        if (tuple(replay["tp_pp_dp"]) != degrees or tuple(replay["stage_layers"]) != layers
                or replay["sequence_length"] != 256 or replay["optimizer_updates"] != WARMUP + TIMED
                or len(fb) != TIMED or len(full) != TIMED
                or any(not 0 < b <= s < math.inf for b, s in zip(fb, full, strict=True))):
            raise ValueError(f"Missing verified holdout training replay for {case}.")
        measured[case] = {"forward_backward_ms": 1000 * mean(fb), "full_step_ms": 1000 * mean(full)}
    predicted = decision["forward_backward_ms"]
    measured_best = min(measured, key=lambda case: measured[case]["forward_backward_ms"])
    result = {**decision, "measured": measured, "measured_forward_backward_winner": measured_best,
              "ranking_matches": measured_best == decision["selected_before_training"],
              "pp2_minus_tp2_estimated_ms": predicted["pp2_auto"] - predicted["tp2"],
              "pp2_minus_tp2_measured_ms": measured["pp2_auto"]["forward_backward_ms"] - measured["tp2"]["forward_backward_ms"]}
    put("stage-probe-result.json", result)
    emit("TEST5_MR_STAGE_PROBE_SELECTION_RESULT", result)
    if not result["ranking_matches"]:
        raise SystemExit("Crius selection does not match the fastest measured forward/backward time.")


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "prepare":
        prepare(Path(sys.argv[1]))
    else:
        {"probe": probe, "prices": prices, "score": score, "report": report}[mode]()
