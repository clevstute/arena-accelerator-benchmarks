import hashlib
import json
import math
import os
import sys
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch


OUT = Path(os.environ["ARENA_S3000_PROFILE"]).resolve().parent
PLANS = {"tp2": ((2, 1, 1), (4,)), "pp2_auto": ((1, 2, 1), (3, 1))}
STAGE_RANKS = {"tp2": ((0, 1),), "pp2_auto": ((0,), (1,))}
TRAIN_LABELS = {"tp2": "baseline", "pp2_auto": "pp_auto"}
WARMUP, TIMED, MICROBATCHES = 2, 5, 4
ACTIVATION_SHAPE = (256, 2, 4096)
ACTIVATION_ELEMENTS = math.prod(ACTIVATION_SHAPE)
TP_COUNTS = {"forward": 32, "backward": 36}
PP_ORDER = {
    0: "forward send forward exchange backward forward exchange backward forward exchange backward recv backward",
    1: "recv forward backward exchange forward backward exchange forward backward exchange forward backward send",
}


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def put(name, data):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def emit(suffix, data):
    print(f"TEST5_S3000_STAGE_PROBE_{suffix}", json.dumps(data, allow_nan=False), flush=True)


def sha256(name):
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def plan(case):
    degrees, layers = PLANS[case]
    return {"tp_pp_dp": list(degrees), "stage_layers": list(layers),
            "num_layers": 4, "sequence_length": 256}


def layout(row):
    return tuple(row["tp_pp_dp"]), tuple(row["stage_layers"])


def prepare():
    for case in PLANS:
        put(f"probe-plan-{case}.json", plan(case))


class LocalWork:
    def wait(self):
        return True


def probe_trainer(timed_trainer, label):
    import torch
    import torch.distributed as dist
    from arena_s3000_device import DEVICE, RANK, accelerator
    from megatron.core.utils import get_attr_wrapped_model

    native_trainer = timed_trainer.__base__
    case = next(case for case in PLANS if TRAIN_LABELS[case] == label)
    is_pipeline = case == "pp2_auto"

    class ProbeTrainer(timed_trainer):
        def _init_forward_backward_func(self, *args, **kwargs):
            super()._init_forward_backward_func(*args, **kwargs)
            native = self.forward_backward_func
            scope = native.__globals__
            timed_steps = {
                f"{phase}_step": self.wrap_phase(phase, scope[f"{phase}_step"])
                for phase in ("forward", "backward")
            }

            @wraps(native)
            def observed(*args, **kwargs):
                config = get_attr_wrapped_model(self.model[0], "config")
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(scope, timed_steps))
                    if is_pipeline:
                        stack.enter_context(patch.object(dist, "batch_isend_irecv", self.synthetic_batch))
                        stack.enter_context(patch.object(config, "finalize_model_grads_func", None))
                    else:
                        reduce = dist.all_reduce

                        def record_reduce(tensor, *args, **kwargs):
                            if self.phase and tensor.device == DEVICE and tensor.numel() == ACTIVATION_ELEMENTS:
                                self.reductions[self.phase] += 1
                            return reduce(tensor, *args, **kwargs)

                        stack.enter_context(patch.object(dist, "all_reduce", record_reduce))
                    return native(*args, **kwargs)

            self.forward_backward_func = observed

        def wrap_phase(self, phase, fn):
            @wraps(fn)
            def timed(*args, **kwargs):
                if self.spans is None:
                    return fn(*args, **kwargs)
                start = accelerator.Event(enable_timing=True)
                end = accelerator.Event(enable_timing=True)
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
                if (op.peer != 1 - RANK or tuple(tensor.shape) != ACTIVATION_SHAPE
                        or tensor.dtype != torch.float16 or tensor.device != DEVICE):
                    raise RuntimeError(f"PP2 rank {RANK} received a different boundary tensor or peer: {op}")
                if op.op is dist.isend:
                    directions.append("send")
                elif op.op is dist.irecv:
                    directions.append("recv")
                    with torch.no_grad():
                        tensor.copy_(self.boundary_sample)
                else:
                    raise RuntimeError(f"Unexpected pipeline operation {op.op}.")
            kind = {("send",): "send", ("recv",): "recv", ("recv", "send"): "exchange"}
            self.order.append(kind[tuple(sorted(directions))])
            return [LocalWork() for _ in operations]

        def train_step(self):
            self.phase = None
            self.order = []
            self.reductions = Counter()
            self.spans = {"forward": [], "backward": []} if self.step_index >= WARMUP else None
            result = native_trainer.train_step(self)
            if self.spans is not None:
                accelerator.synchronize()
                data = {phase: [start.elapsed_time(end) for start, end in events]
                        for phase, events in self.spans.items()}
                if any(len(values) != MICROBATCHES or any(not 0 < ms < math.inf for ms in values)
                       for values in data.values()):
                    raise RuntimeError(f"Rank {RANK} did not produce four valid timings per phase: {data}")
                if is_pipeline and self.order != PP_ORDER[RANK].split():
                    raise RuntimeError(f"Unexpected synchronous PP2 schedule on rank {RANK}: {self.order}")
                if not is_pipeline and self.reductions != TP_COUNTS:
                    raise RuntimeError(f"Unexpected TP2 communication on rank {RANK}: {self.reductions}")
                self.samples.append({**data, "order": self.order, "activation_reductions": dict(self.reductions)})
            self.step_index += 1
            self.spans = None
            return result

        def train(self, *args, **kwargs):
            config = self.validate_layout()
            if is_pipeline and not config.batch_p2p_sync:
                raise RuntimeError("PP2 requires synchronization at each batched exchange.")
            self.step_index, self.phase, self.samples = 0, None, []
            if is_pipeline:
                with torch.no_grad():
                    bound = 0.02 if RANK == 0 else 0.10
                    self.boundary_sample = torch.empty(ACTIVATION_SHAPE, dtype=torch.float16, device=DEVICE)
                    self.boundary_sample.uniform_(-bound, bound)
            initial = self.check_weight.detach().cpu().clone()
            skipped = 0

            def skip_update(*args, **kwargs):
                nonlocal skipped
                skipped += 1

            with patch.object(self.optimizer.optimizer, "step", skip_update):
                losses, _ = native_trainer.train(self, metric_types=["train_step"])

            unchanged = torch.equal(initial, self.check_weight.detach().cpu())
            if is_pipeline and RANK == 0:
                valid_losses = all(step is None for step in losses)
            else:
                valid_losses = all(step is not None and len(step) == MICROBATCHES
                                   and all(math.isfinite(row["lm loss"].item()) for row in step)
                                   for step in losses)
            if (skipped != WARMUP + TIMED or self.step_index != skipped or len(losses) != skipped
                    or len(self.samples) != TIMED or not unchanged or not valid_losses):
                raise RuntimeError(f"Rank {RANK} failed the frozen-weight probe checks.")
            put(f"probe-{case}-rank{RANK}.json", {"case": case, "rank": RANK, "stage": self.stage,
                "steps": self.samples, "skipped_weight_updates": skipped, "sampled_weight_unchanged": unchanged})
            emit("RANK", {"case": case, "rank": RANK, "stage": self.stage,
                 "backward_ms_per_microbatch_by_step": [mean(step["backward"]) for step in self.samples],
                 "skipped_weight_updates": skipped})
            return losses, None

    return ProbeTrainer


def prices():
    rows = {}
    for case, stages in STAGE_RANKS.items():
        rows[case] = []
        for stage, ranks in enumerate(stages):
            data = {rank: read(f"probe-{case}-rank{rank}.json") for rank in ranks}
            if any((row["case"], row["stage"], row["rank"]) != (case, stage, rank)
                   or not row["sampled_weight_unchanged"] or row["skipped_weight_updates"] != WARMUP + TIMED
                   or len(row["steps"]) != TIMED for rank, row in data.items()):
                raise RuntimeError(f"Incomplete stage timings for {case} stage {stage}.")
            samples = [
                mean(max(row["steps"][step]["backward"][mb] for row in data.values()) for mb in range(MICROBATCHES))
                for step in range(TIMED)
            ]
            if any(not 0 < sample < math.inf for sample in samples):
                raise RuntimeError(f"Invalid stage timings for {case} stage {stage}: {samples}")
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
    native_include = tuner.include_even_partitions
    price_rows = read("stage-probe-prices.json")
    case_by_layout = {value: case for case, value in PLANS.items()}
    scored_inputs = {}

    def covered_plans(*args, **kwargs):
        return [p for p in native_include(*args, **kwargs) if tuner.layout_key(p) in case_by_layout]

    def checked_profile(self, *args, **kwargs):
        result = native_profile(self, *args, **kwargs)
        if tuner.layout_key(kwargs["parallelism_plan"]) != PLANS["tp2"]:
            return result
        counts = {}
        for phase, key in (("forward", "graph"), ("backward", "bw_graph")):
            counts[phase] = MICROBATCHES * sum(
                node.layer_type == "all_reduce" and node.node_parallelism == "tp"
                and math.prod(shape_dims(node.input_shapes)) == ACTIVATION_ELEMENTS
                for node in kwargs[key].nodes
            )
        if counts != TP_COUNTS:
            raise RuntimeError(f"TP2 graph counts differ from the stage probe: {counts}")
        emit("GRAPH_COUNTS", counts)
        return result

    def stage_probe_score(self, stages, grad_sync, p2p, parallelism_plan, only_forward=False):
        case = case_by_layout.get(tuner.layout_key(parallelism_plan))
        if only_forward or case is None:
            return native_model(self, stages, grad_sync, p2p, parallelism_plan, only_forward)
        if (parallelism_plan.pipeline_type != "1f1b" or parallelism_plan.num_microbatches != MICROBATCHES
                or parallelism_plan.pipeline_overlap_p2p_comm or len(stages) != len(STAGE_RANKS[case])
                or len(grad_sync) != len(stages) or any(grad_sync)):
            raise RuntimeError(f"Unexpected schedule or DP gradient synchronization for {case}.")
        adjusted = [[float(row[0]), price["backward_ms_per_microbatch"]]
                    for row, price in zip(stages, price_rows[case], strict=True)]
        p2p_data = [[float(ms) for ms in row] for row in p2p]
        if case == "pp2_auto":
            if (len(p2p_data) != 1 or len(p2p_data[0]) != 3
                    or any(not 0 < ms < math.inf for ms in p2p_data[0])):
                raise RuntimeError(f"Missing S3000 P2P data for the pipeline boundary: {p2p_data}")
        elif p2p_data:
            raise RuntimeError("TP2 should have no PP boundary.")
        result = native_model(self, adjusted, grad_sync, p2p, parallelism_plan, only_forward)
        scored_inputs[case] = {"stage_inputs_ms": adjusted, "p2p_ms": p2p_data,
            "original_backward_ms": [float(row[1]) for row in stages], "estimate_ms": float(result)}
        return result

    with (
        patch.object(tuner, "include_even_partitions", covered_plans),
        patch.object(profiler, "profile", checked_profile),
        patch.object(profiler, "_model_e2e_pipeline_latency_with_oom_check", stage_probe_score),
    ):
        tuner.main()

    candidates = {case_by_layout[layout(row)]: row for row in read("candidates.json")}
    if set(candidates) != set(PLANS) or set(scored_inputs) != set(PLANS):
        raise RuntimeError(f"Expected both scored layouts, got {list(candidates)}.")
    selected = case_by_layout[layout(read("s3000-test5-plan.json"))]
    estimates = {}
    for case, row in candidates.items():
        score_ms = row["estimated_forward_backward_ms"]
        if (score_ms is None or not 0 < score_ms < math.inf
                or not math.isclose(score_ms, scored_inputs[case]["estimate_ms"], rel_tol=1e-7)):
            raise RuntimeError(f"Invalid stage-probe score for {case}: {row}")
        estimates[case] = score_ms
        put(f"replay-plan-{case}.json", {**row, **plan(case)})
    if not math.isclose(estimates[selected], min(estimates.values()), rel_tol=1e-7):
        raise RuntimeError(f"Arena selection disagrees with the scores: {estimates}")
    decision = {"selected_before_training": selected, "forward_backward_ms": estimates,
                "price_sha256": sha256("stage-probe-prices.json"), "scored_inputs": scored_inputs}
    put("stage-probe-selection.json", decision)
    emit("SELECTION", decision)


def get_decision():
    decision = read("stage-probe-selection.json")
    if sha256("stage-probe-prices.json") != decision["price_sha256"]:
        raise RuntimeError("Stage prices changed after selection.")
    scores = decision["forward_backward_ms"]
    selected = decision["selected_before_training"]
    if (set(scores) != set(PLANS) or selected not in scores
            or any(not 0 < value < math.inf for value in scores.values())
            or not math.isclose(scores[selected], min(scores.values()), rel_tol=1e-7)):
        raise RuntimeError(f"Invalid saved selection: {decision}")
    return decision


def report():
    decision = get_decision()
    measured = {}
    for case in PLANS:
        row = read(f"replay-{case}.json")
        if (layout(row) != PLANS[case] or row["case"] != TRAIN_LABELS[case]
                or row["num_layers"] != 4 or row["sequence_length"] != 256 or row["tokens_per_step"] != 2048
                or len(row["step_times_ms"]) != TIMED
                or not all(0 < ms < math.inf for ms in row["step_times_ms"])
                or not math.isclose(row["step_ms"], mean(row["step_times_ms"]), rel_tol=1e-7)
                or not 0 < row["forward_backward_ms"] <= row["step_ms"] < math.inf):
            raise RuntimeError(f"Invalid independent training replay for {case}: {row}")
        measured[case] = {"forward_backward_ms": row["forward_backward_ms"], "full_step_ms": row["step_ms"],
                          "tokens_per_second": row["tokens_per_second"], "step_times_ms": row["step_times_ms"]}
    predicted = decision["forward_backward_ms"]
    measured_best = min(measured, key=lambda case: measured[case]["forward_backward_ms"])
    result = {**decision, "transport": "gloo_cpu_staged", "measured": measured,
              "measured_forward_backward_winner": measured_best,
              "measured_full_step_winner": min(measured, key=lambda case: measured[case]["full_step_ms"]),
              "ranking_matches": measured_best == decision["selected_before_training"],
              "pp2_minus_tp2_estimated_ms": predicted["pp2_auto"] - predicted["tp2"],
              "pp2_minus_tp2_measured_ms": measured["pp2_auto"]["forward_backward_ms"] - measured["tp2"]["forward_backward_ms"]}
    put("stage-probe-result.json", result)
    emit("SELECTION_RESULT", result)


if __name__ == "__main__":
    action = sys.argv.pop(1)
    {"prepare": prepare, "prices": prices, "score": score, "report": report}[action]()
