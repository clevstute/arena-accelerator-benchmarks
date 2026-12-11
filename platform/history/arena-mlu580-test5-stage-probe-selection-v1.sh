#!/usr/bin/env bash
# Run this on both MLU580 nodes. Rank 0 saves the prices, decision and final result.
set -euo pipefail
if [[ "${1:-}" == --help ]] || (( $# )); then
    printf 'Usage: bash %s   # run on cpu-04 and cpu-07\n' "${0##*/}"
    exit 0
fi

case "$(hostname -s)" in
    cpu-04) rank=0; trial="$HOME/arena-mlu-pt24.1dAFHZ" ;;
    cpu-07) rank=1; trial="$HOME/arena-mlu-pt24-cpu07" ;;
    *) printf '%s\n' 'Run on cpu-04 and cpu-07.' >&2; exit 2 ;;
esac
repo="$trial/arena-mlu-train-smoke/crius-torch"
py="$trial/.venv/bin/python"
profile="$trial/arena-mlu-dual-tuning/mlu580-dual-profile.pkl"
for path in "$py" "$repo/scripts/bench_megatron.py" "$repo/scripts/bench_parallel_tuner.py"; do
    [[ -s "$path" ]] || { printf 'Missing input: %s\n' "$path" >&2; exit 1; }
done
if [[ "$rank" == 0 && ! -s "$profile" ]]; then
    printf 'Missing MLU580 operator and CNCL P2P profile: %s\n' "$profile" >&2
    exit 1
fi
export NEUWARE_HOME=/usr/local/neuware
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GLOO_SOCKET_IFNAME=enp3s0f0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$repo"

out=$(mktemp -d "$trial/arena-mlu-stage-probe.XXXXXX")
exec > >(tee "$out/run.log") 2>&1
printf 'TEST5_MLU_STAGE_PROBE_DIR rank=%s %s\n' "$rank" "$out"
if [[ "$rank" == 0 ]]; then
    cp -- "$profile" "$out/mlu580-dual-profile.pkl"
fi

cat > "$out/stage_trial.py" <<'PY_STAGE'
"""Two-node MLU580 port of the Test 5 stage-probe selection experiment."""

import hashlib
import inspect
import json
import math
import os
import runpy
import sys
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import mean, median
from textwrap import dedent
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
LAYOUTS = {"tp2": ((2, 1, 1), (4,)), "pp2_auto": ((1, 2, 1), (3, 1))}
PHASES = ("forward", "backward")
WARMUP, TIMED, MICROBATCHES = 2, 5, 4
SEQ, BATCH, HIDDEN, HEADS, VOCAB = 256, 8, 4096, 32, 50000
SHAPE = (SEQ, BATCH // MICROBATCHES, HIDDEN)
ELEMENTS = math.prod(SHAPE)
TP_COUNTS = {"forward": 32, "backward": 36}
PP_ORDER = (
    "forward send forward exchange backward forward exchange backward forward exchange backward recv backward",
    "recv forward backward exchange forward backward exchange forward backward exchange forward backward send",
)


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def put(name, value):
    with (OUT / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def emit(suffix, value):
    print(f"TEST5_MLU_STAGE_PROBE_{suffix}", json.dumps(value, allow_nan=False), flush=True)


def digest(name):
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def valid_ms(value):
    return 0 < value < math.inf


def pp2_1f1b(stages, grad_sync, p2p, microbatches):
    f0, b0 = stages[0]
    f1, b1 = stages[1]
    activation, gradient, exchange = p2p[0]
    last_stage = f1 + b1
    latency = f0 + activation
    if microbatches == 1:
        latency += last_stage
    else:
        latency += max(f0, last_stage) + exchange
        latency += (microbatches - 2) * (max(f0 + b0, last_stage) + exchange)
        latency += max(b0, last_stage)
    return latency + gradient + b0 + max(grad_sync)


def phase_prices(case, observations):
    if len(observations) != 2 or any(len(steps) != TIMED for steps in observations):
        raise RuntimeError(f"Incomplete two-rank timings for {case}.")
    if any(
        len(step) != MICROBATCHES or any(len(mb) != 2 or not all(map(valid_ms, mb)) for mb in step)
        for steps in observations for step in steps
    ):
        raise RuntimeError(f"Invalid microbatch spans for {case}.")
    groups = ((0, 1),) if case == "tp2" else ((0,), (1,))
    prices = []
    for stage, ranks in enumerate(groups):
        samples = [
            mean(max(observations[rank][step][mb][1] for rank in ranks) for mb in range(MICROBATCHES))
            for step in range(TIMED)
        ]
        prices.append({"stage": stage, "backward_ms_per_microbatch": median(samples),
                       "per_step_backward_ms_per_microbatch": samples})
    return prices


def degrees_and_layers(plan):
    return (
        (plan.tensor_parallel_degree, plan.pipeline_parallel_degree, plan.data_parallel_degree),
        tuple(plan.pipeline_num_layers_per_stage),
    )


def shape_dims(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from shape_dims(item)
    else:
        yield int(value)


def score():
    import torch
    import torch.distributed as dist
    from crius.core.grid_planner.planner import CriusParallelPlanner
    from crius.core.profiler import CriusDistProfiler
    from crius.core.tuner import CriusParallelTuner
    from crius.global_envs import global_configs

    prices = {case: phase_prices(case, read(f"probe-{case}-both-ranks.json")) for case in LAYOUTS}
    put("stage-probe-prices.json", prices)
    emit("PRICES", prices)
    vocab = read("vocab-communication.json")
    if (vocab["transport"] != "cross_node_cncl" or vocab["tensor_shape"] != list(SHAPE[:2])
            or vocab["reductions"] != ["max", "sum", "sum"] or not valid_ms(vocab["per_microbatch_ms"])):
        raise RuntimeError(f"Invalid vocabulary profile: {vocab}.")
    layouts = {layout: case for case, layout in LAYOUTS.items()}
    original_tune = CriusParallelTuner.tune
    original_enumerate = CriusParallelPlanner._enumerate_candidate_parallelism_plans
    original_score = CriusDistProfiler._model_e2e_pipeline_latency_with_oom_check
    original_profile = CriusDistProfiler.profile
    scored_inputs = {}

    def enumerate_dp1(self, *args, **kwargs):
        return [plan for plan in original_enumerate(self, *args, **kwargs) if plan.data_parallel_degree == 1]

    def corrected_tune(self, *args, **kwargs):
        rules = global_configs.comm_op_insert_rules
        fwd, bwd = "all_reduce:tp:forward", "all_reduce:tp:backward"
        original = (rules[fwd]["after_nodes"], rules[bwd]["skip_first_n"], rules[bwd]["interval"])
        if original not in ((["contiguous"], 4, 4), (["matmul"], 0, 2)):
            raise RuntimeError(f"Unexpected TP graph insertion rules: {original}.")
        with patch.dict(rules, {
            fwd: {**rules[fwd], "after_nodes": ["matmul"]},
            bwd: {**rules[bwd], "skip_first_n": 0, "interval": 2},
        }):
            selected, score_ms = original_tune(self, *args, **kwargs)
        case = layouts.get(degrees_and_layers(selected))
        estimates = {name: row["estimate_ms"] for name, row in scored_inputs.items()}
        if set(estimates) != set(LAYOUTS) or case not in estimates or not math.isclose(
            score_ms, min(estimates.values()), rel_tol=1e-7
        ):
            raise RuntimeError(f"Arena selection disagrees with the two candidate scores: {estimates}.")
        decision = {"selected_before_training": case, "forward_backward_ms": estimates,
                    "price_sha256": digest("stage-probe-prices.json"), "scored_inputs": scored_inputs}
        put("stage-probe-selection.json", decision)
        emit("SELECTION", decision)
        return selected, score_ms

    def checked_profile(self, *args, **kwargs):
        result = original_profile(self, *args, **kwargs)
        if degrees_and_layers(kwargs["parallelism_plan"]) == LAYOUTS["tp2"]:
            counts = {
                phase: MICROBATCHES * sum(
                    node.layer_type == "all_reduce" and getattr(node, "node_parallelism", None) == "tp"
                    and math.prod(shape_dims(node.input_shapes)) == ELEMENTS
                    and (getattr(node, "latency", None) or 0) > 0
                    for node in kwargs[graph].nodes
                )
                for phase, graph in zip(PHASES, ("graph", "bw_graph"), strict=True)
            }
            if counts != TP_COUNTS:
                raise RuntimeError(f"TP2 scored activation reductions differ from the probe: {counts}.")
            emit("GRAPH_COUNTS", counts)
        return result

    def stage_score(self, stages, grad_sync, p2p, plan, only_forward=False):
        case = layouts.get(degrees_and_layers(plan))
        if (case is None or only_forward or plan.pipeline_type != "1f1b"
                or plan.num_microbatches != MICROBATCHES or plan.pipeline_overlap_p2p_comm
                or len(grad_sync) != len(stages) or any(grad_sync)):
            raise RuntimeError(f"Unexpected candidate or schedule: {plan}.")
        adjusted = [[float(row[0]), probe["backward_ms_per_microbatch"]]
                    for row, probe in zip(stages, prices[case], strict=True)]
        p2p_ms = [[float(ms) for ms in row] for row in p2p]
        if case == "tp2":
            if p2p_ms:
                raise RuntimeError("TP2 must have no pipeline boundary.")
            adjusted[0][0] += vocab["per_microbatch_ms"]
            result = original_score(self, adjusted, grad_sync, p2p, plan, only_forward)
        else:
            if len(p2p_ms) != 1 or len(p2p_ms[0]) != 3 or not all(map(valid_ms, p2p_ms[0])):
                raise RuntimeError(f"Invalid cross-node pipeline P2P prices: {p2p_ms}.")
            result = pp2_1f1b(adjusted, grad_sync, p2p_ms, MICROBATCHES)
        if not valid_ms(result):
            raise RuntimeError(f"Invalid estimate for {case}: {result}.")
        scored_inputs[case] = {"stage_inputs_ms": adjusted, "p2p_ms": p2p_ms,
                               "original_backward_ms": [float(row[1]) for row in stages],
                               "estimate_ms": float(result)}
        return result

    entry = Path("scripts/bench_parallel_tuner.py").resolve()
    source = entry.read_text(encoding="utf-8")
    old = "    global_configs.num_nodes = 1\n"
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected topology setup in {entry}.")
    source = source.replace(old, "    global_configs.num_nodes = 2\n", 1)
    global_configs.per_device_memory_capacity_in_gb = torch.mlu.get_device_properties(0).total_memory / 1024**3
    sys.argv[0] = str(entry)
    try:
        with (
            patch.object(CriusParallelPlanner, "_enumerate_candidate_parallelism_plans", enumerate_dp1),
            patch.object(CriusParallelTuner, "tune", corrected_tune),
            patch.object(CriusDistProfiler, "profile", checked_profile),
            patch.object(CriusDistProfiler, "_model_e2e_pipeline_latency_with_oom_check", stage_score),
        ):
            exec(compile(source, str(entry), "exec"), {"__name__": "__main__", "__file__": str(entry)})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def profile_vocabulary(torch, dist, group, device, rank):
    operations = (dist.ReduceOp.MAX, dist.ReduceOp.SUM, dist.ReduceOp.SUM)
    tensors = [torch.empty(SHAPE[:2], device=device, dtype=torch.float32) for _ in operations]
    warmup, observed = 10, 50
    samples = []
    for index in range(warmup + observed):
        for tensor in tensors:
            tensor.fill_(rank + 1)
        torch.mlu.synchronize()
        dist.barrier(group=group)
        torch.mlu.synchronize()
        start = perf_counter()
        for tensor, operation in zip(tensors, operations, strict=True):
            dist.all_reduce(tensor, op=operation, group=group)
        torch.mlu.synchronize()
        if index >= warmup:
            samples.append(1000 * (perf_counter() - start))
    if not all((tensor == value).all().item() for tensor, value in zip(tensors, (2, 3, 3), strict=True)):
        raise RuntimeError(f"Invalid vocabulary collective values on rank {rank}.")
    worst = torch.tensor(samples, device=device, dtype=torch.float32)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group)
    timings = worst.cpu().tolist()
    if not all(map(valid_ms, timings)):
        raise RuntimeError(f"Invalid vocabulary collective timings on rank {rank}.")
    if rank == 0:
        data = {"transport": "cross_node_cncl", "tensor_shape": SHAPE[:2], "dtype": "float32",
                "reductions": ["max", "sum", "sum"], "timed_samples": observed,
                "per_microbatch_ms": mean(timings)}
        put("vocab-communication.json", data)
        emit("VOCAB_COMM", data)


class LocalWork:
    def wait(self):
        return True


def training(mode, case):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.utils import get_attr_wrapped_model
    from crius.train_backend.megatron import layers, transformer_block
    from crius.train_backend.megatron.gpt_model import GPTModel
    from crius.train_backend.megatron.training import trainer, utils

    degrees, partition = LAYOUTS[case]
    is_pipeline = degrees[1] == 2
    probe = mode == "probe"
    rank = int(os.environ["RANK"])
    device = torch.device("mlu:0")
    loss_check = {}

    def cross_entropy(model, labels, logits):
        targets = labels.transpose(0, 1).contiguous()
        tp = parallel_state.get_tensor_model_parallel_world_size()
        if logits.shape[:2] != targets.shape or logits.size(-1) * tp != model.vocab_size:
            raise RuntimeError(f"Unexpected logits/targets shape for TP{tp}: {logits.shape}, {targets.shape}.")
        if tp == 2:
            output = tensor_parallel.vocab_parallel_cross_entropy(logits.contiguous(), targets)
        else:
            output = F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1), reduction="none")
            output = output.view_as(targets)
        if not loss_check:
            # Check a sampled full-vocabulary reference during the first warmup microbatch.
            with torch.no_grad():
                selected = logits.detach().flatten(0, 1)[::128].contiguous()
                if tp == 2:
                    shards = [torch.empty_like(selected) for _ in range(tp)]
                    dist.all_gather(shards, selected, group=parallel_state.get_tensor_model_parallel_group())
                    selected = torch.cat(shards, dim=-1)
                sample_targets = targets.reshape(-1)[::128].contiguous()
                expected = F.cross_entropy(selected.float(), sample_targets, reduction="none")
                actual = output.detach().reshape(-1)[::128]
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=5e-5)
                loss_check["sampled_loss_max_abs"] = (actual - expected).abs().max().item()
        return output.transpose(0, 1).contiguous()

    def all_reduce_activation(tensor):
        group = parallel_state.get_tensor_model_parallel_group()
        if group.size() > 1:
            tensor = tensor.contiguous()
            dist.all_reduce(tensor, group=group)
        return tensor

    def partitioned_builder(original):
        def stage_layers(config):
            if config.num_layers != sum(partition) or config.pipeline_model_parallel_size != len(partition):
                raise RuntimeError(f"Invalid layer split {partition}.")
            return partition[parallel_state.get_pipeline_model_parallel_rank()]

        def stage_indices(count):
            stage = parallel_state.get_pipeline_model_parallel_rank()
            first = sum(partition[:stage])
            return range(first, first + count)

        scope = dict(vars(transformer_block), stage_layers=stage_layers, stage_indices=stage_indices)
        source = dedent(inspect.getsource(original))
        for old, new in (
            ("self.config.num_layers // global_configs.pipeline_model_parallel_size", "stage_layers(self.config)"),
            ("range(num_layers)", "stage_indices(num_layers)"),
        ):
            if source.count(old) != 1:
                raise RuntimeError("Could not apply the PP2 partition to the MLU benchmark.")
            source = source.replace(old, new, 1)
        exec(compile(source, inspect.getfile(original), "exec"), scope)
        return scope["_build_layers"]

    class StageTrainer(trainer.Trainer):
        def _init_forward_backward_func(self):
            super()._init_forward_backward_func()
            self.spans = None
            self.order, self.reductions = [], Counter()
            self.index, self.samples = 0, []
            if not probe:
                return
            schedule = self.forward_backward_func
            scope = schedule.__globals__
            timers = {f"{phase}_step": self.timed_phase(phase, scope[f"{phase}_step"]) for phase in PHASES}

            @wraps(schedule)
            def traced(*args, **kwargs):
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(scope, timers))
                    if is_pipeline:
                        config = get_attr_wrapped_model(self.model[0], "config")
                        stack.enter_context(patch.object(config, "finalize_model_grads_func", None))
                        stack.enter_context(patch.object(dist, "batch_isend_irecv", self.synthetic_batch))
                    elif self.spans is not None:
                        native_reduce = dist.all_reduce

                        def count_reduce(tensor, *reduce_args, **reduce_kwargs):
                            if (self.active_phase is not None and tensor.device == device
                                    and tensor.dtype == torch.float16 and tensor.numel() == ELEMENTS):
                                self.reductions[self.active_phase] += 1
                            return native_reduce(tensor, *reduce_args, **reduce_kwargs)

                        stack.enter_context(patch.object(dist, "all_reduce", count_reduce))
                    return schedule(*args, **kwargs)

            self.forward_backward_func = traced

        def timed_phase(self, phase, function):
            @wraps(function)
            def timed(*args, **kwargs):
                if self.spans is None:
                    return function(*args, **kwargs)
                start = torch.mlu.Event(enable_timing=True)
                end = torch.mlu.Event(enable_timing=True)
                self.active_phase = phase
                self.order.append(phase)
                start.record()
                try:
                    return function(*args, **kwargs)
                finally:
                    end.record()
                    self.spans[phase].append((start, end))
                    self.active_phase = None
            return timed

        def synthetic_batch(self, operations):
            directions = []
            for op in operations:
                tensor = op.tensor
                if (op.peer != 1 - rank or tuple(tensor.shape) != SHAPE
                        or tensor.dtype != torch.float16 or tensor.device != device):
                    raise RuntimeError(f"Unexpected PP2 boundary on rank {rank}: {op}.")
                if op.op is dist.isend:
                    directions.append("send")
                elif op.op is dist.irecv:
                    directions.append("recv")
                    with torch.no_grad():
                        tensor.copy_(self.boundary)
                else:
                    raise RuntimeError(f"Unexpected PP2 operation: {op.op}.")
            if self.spans is not None:
                kinds = {("send",): "send", ("recv",): "recv", ("recv", "send"): "exchange"}
                self.order.append(kinds[tuple(sorted(directions))])
            return [LocalWork() for _ in operations]

        def train_step(self):
            dist.barrier()
            torch.mlu.synchronize()
            start = perf_counter()
            self.active_phase = None
            self.order, self.reductions = [], Counter()
            self.spans = {phase: [] for phase in PHASES} if probe and self.index >= WARMUP else None
            result = super().train_step()
            torch.mlu.synchronize()
            elapsed = perf_counter() - start
            if self.spans is not None:
                events = {
                    phase: [start.elapsed_time(end) for start, end in pairs]
                    for phase, pairs in self.spans.items()
                }
                if any(len(row) != MICROBATCHES or not all(map(valid_ms, row)) for row in events.values()):
                    raise RuntimeError(f"Invalid stage spans on rank {rank}: {events}.")
                if is_pipeline and self.order != PP_ORDER[rank].split():
                    raise RuntimeError(f"Unexpected synchronous two-stage 1F1B order: {self.order}.")
                if not is_pipeline and self.reductions != TP_COUNTS:
                    raise RuntimeError(f"Unexpected TP2 activation reductions on rank {rank}: {self.reductions}.")
                self.samples.append(list(zip(*(events[phase] for phase in PHASES), strict=True)))
            if not probe and self.index >= WARMUP:
                self.samples.append((elapsed, self.timer._records["train_step"][-1].elapsed))
            self.index += 1
            self.spans = None
            return result

        def train(self, metric_types=()):
            config = self.megatron_config
            model = get_attr_wrapped_model(self.model[0], "decoder", return_model_obj=True)
            stage = parallel_state.get_pipeline_model_parallel_rank()
            first = sum(partition[:stage])
            actual_ids = [layer.layer_number for layer in model.decoder.layers]
            expected_ids = list(range(first + 1, first + partition[stage] + 1))
            actual = (config.tensor_model_parallel_size, config.pipeline_model_parallel_size,
                      parallel_state.get_data_parallel_world_size())
            workload = (config.num_layers, config.global_batch_size, config.sequence_length,
                        config.num_micro_batches, config.hidden_size, config.num_attention_heads, config.vocab_size)
            if (str(dist.get_backend()) != "cncl" or dist.get_world_size() != 2 or actual != degrees
                    or actual_ids != expected_ids or workload != (4, BATCH, SEQ, MICROBATCHES, HIDDEN, HEADS, VOCAB)
                    or config.num_iters != WARMUP + TIMED or next(model.parameters()).device != device):
                raise RuntimeError(f"Invalid MLU Test 5 layout on rank {rank}: {actual}, {actual_ids}, {workload}.")
            if is_pipeline and (not config.batch_p2p_comm or not config.batch_p2p_sync or config.overlap_p2p_comm):
                raise RuntimeError("Expected synchronous batched PP2 P2P.")
            if probe and is_pipeline:
                bound = 0.02 if rank == 0 else 0.10
                self.boundary = torch.empty(SHAPE, device=device, dtype=torch.float16).uniform_(-bound, bound)
            if probe and not is_pipeline:
                profile_vocabulary(torch, dist, parallel_state.get_tensor_model_parallel_group(), device, rank)

            weight = model.decoder.layers[0].input_layernorm.weight
            master = next(
                main
                for models, mains in zip(self.optimizer.float16_groups,
                                         self.optimizer.fp32_from_float16_groups, strict=True)
                for param, main in zip(models, mains, strict=True) if param is weight
            )
            def snapshot():
                return [t.detach().flatten()[::64].cpu().clone() for t in (weight, master)]

            before = snapshot()
            start_samples = self.opt_param_scheduler.num_steps
            optimizer = self.optimizer.optimizer
            native_step = optimizer.step
            calls = 0

            def step(*args, **kwargs):
                nonlocal calls
                calls += 1
                if not probe:
                    return native_step(*args, **kwargs)

            with patch.object(optimizer, "step", step):
                losses, metric = super().train(metric_types=["train_step"])
            after = snapshot()
            unchanged = all(torch.equal(old, new) for old, new in zip(before, after, strict=True))
            valid = (
                calls == self.index == len(losses) == WARMUP + TIMED and len(self.samples) == TIMED
                and (not probe or unchanged) and (probe or not unchanged)
                and all(torch.isfinite(sample).all().item() for sample in before + after)
            )
            if not probe:
                valid = valid and self.opt_param_scheduler.num_steps - start_samples == calls * BATCH
                valid = valid and all(0 < fb <= full < math.inf for full, fb in self.samples)
            if model.post_process:
                valid = valid and bool(loss_check) and all(
                    batch is not None and len(batch) == MICROBATCHES
                    and all(math.isfinite(entry["lm loss"].item()) for entry in batch)
                    for batch in losses
                )
            else:
                valid = valid and all(batch is None for batch in losses)
            accepted = torch.tensor([float(valid)], device=device)
            dist.all_reduce(accepted, op=dist.ReduceOp.SUM)
            if accepted.item() != 2:
                raise RuntimeError(f"Rejected {mode} on rank {rank}: calls={calls}, samples={len(self.samples)}, "
                                   f"weight_unchanged={unchanged}, local_checks={valid}.")
            if probe:
                gathered = torch.zeros((2, TIMED, MICROBATCHES, 2), device=device, dtype=torch.float32)
                gathered[rank].copy_(torch.tensor(self.samples, device=device, dtype=torch.float32))
                dist.all_reduce(gathered)
                if rank == 0:
                    put(f"probe-{case}-both-ranks.json", gathered.cpu().tolist())
            else:
                gathered = torch.tensor(self.samples, device=device, dtype=torch.float32)
                dist.all_reduce(gathered, op=dist.ReduceOp.MAX)
                if rank == 0:
                    full, fb = zip(*gathered.cpu().tolist(), strict=True)
                    put(f"replay-{case}.json", {"tp_pp_dp": degrees, "stage_layers": partition,
                         "tokens_per_step": BATCH * SEQ, "optimizer_updates": calls,
                         "step_seconds": full, "forward_backward_seconds": fb})
            emit("RANK", {"mode": mode, "case": case, "rank": rank, "layer_ids": actual_ids,
                          "skipped_weight_updates" if probe else "optimizer_updates": calls,
                          "sampled_weights_unchanged": unchanged, **loss_check})
            return losses, metric

    native_optimizer = utils.get_optimizer_and_scheduler

    def unit_loss_scale(*args, **kwargs):
        kwargs["loss_scale"] = 1.0
        return native_optimizer(*args, **kwargs)

    sys.argv = ["scripts/bench_megatron.py", "--num-nodes", "2", "--tp-degree", str(degrees[0]),
                "--pp-degree", str(degrees[1]), "--dp-degree", "1", "--num-iters", str(WARMUP + TIMED),
                *sys.argv[1:]]
    torch.manual_seed(1234)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(utils, "get_optimizer_and_scheduler", unit_loss_scale))
            stack.enter_context(patch.object(trainer, "Trainer", StageTrainer))
            stack.enter_context(patch.object(trainer, "time", SimpleNamespace(sleep=lambda _: None)))
            stack.enter_context(patch.object(GPTModel, "compute_language_model_loss", cross_entropy))
            stack.enter_context(patch.object(layers, "_reduce", all_reduce_activation))
            if is_pipeline:
                block = transformer_block.TransformerBlock
                stack.enter_context(patch.object(block, "_build_layers", partitioned_builder(block._build_layers)))
            runpy.run_path("scripts/bench_megatron.py", run_name="__main__")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def report():
    decision = read("stage-probe-selection.json")
    if digest("stage-probe-prices.json") != decision["price_sha256"]:
        raise RuntimeError("Stage prices changed after the pre-training decision.")
    measured = {}
    for case, layout in LAYOUTS.items():
        row = read(f"replay-{case}.json")
        full, fb = row["step_seconds"], row["forward_backward_seconds"]
        if ((tuple(row["tp_pp_dp"]), tuple(row["stage_layers"])) != layout
                or row["optimizer_updates"] != WARMUP + TIMED or row["tokens_per_step"] != BATCH * SEQ
                or len(full) != TIMED or len(fb) != TIMED
                or not all(0 < a <= b < math.inf for a, b in zip(fb, full, strict=True))):
            raise RuntimeError(f"Invalid replay record for {case}: {row}.")
        measured[case] = {"forward_backward_ms": 1000 * mean(fb), "full_step_ms": 1000 * mean(full),
                          "tokens_per_second": row["tokens_per_step"] / mean(full),
                          "verified_optimizer_updates_per_rank": row["optimizer_updates"]}
    winner = min(measured, key=lambda case: measured[case]["forward_backward_ms"])
    result = {**decision, "transport": "cross_node_cncl", "measured": measured,
              "measured_forward_backward_winner": winner,
              "measured_full_step_winner": min(measured, key=lambda case: measured[case]["full_step_ms"]),
              "ranking_matches": winner == decision["selected_before_training"]}
    put("stage-probe-result.json", result)
    emit("SELECTION_RESULT", result)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "report":
        report()
    else:
        import torch_mlu.utils.gpu_migration
        from torch.distributed.elastic.multiprocessing.errors import record

        if mode == "score":
            record(score)()
        else:
            case = sys.argv.pop(1)
            record(training)(mode, case)
PY_STAGE

run_logged() {
    local name=$1 status
    shift
    printf 'TEST5_MLU_STAGE_PROBE_STAGE rank=%s %s\n' "$rank" "$name"
    "$@" > "$out/$name.log" 2>&1 || {
        status=$?
        tail -n 100 "$out/$name.log" >&2
        return "$status"
    }
    grep '^TEST5_MLU_STAGE_PROBE_' "$out/$name.log"
}

launcher=("$py" -u -m torch.distributed.run --nproc-per-node=1 --max-restarts=0)
workload=(--batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
          --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4)
port="${ARENA_MLU_STAGE_PROBE_PORT:-29664}"
if [[ ! "$port" =~ ^[0-9]{4,5}$ ]] || (( 10#$port < 1024 || 10#$port > 65532 )); then
    printf 'Invalid base TCP port: %s\n' "$port" >&2
    exit 2
fi
port=$((10#$port))

run_distributed() {
    local mode=$1 layout=$2
    run_logged "$mode-$layout" timeout -k 15s 1200s "${launcher[@]}" \
        --nnodes=2 --node-rank="$rank" --master-addr=10.2.64.4 --master-port="$port" \
        --rdzv-conf=timeout=600 "$out/stage_trial.py" "$mode" "$layout" "${workload[@]}"
    port=$((port + 1))
}

run_distributed probe tp2
run_distributed probe pp2_auto
if [[ "$rank" == 0 ]]; then
    run_logged tuner timeout -k 15s 540s "${launcher[@]}" --standalone \
        "$out/stage_trial.py" score --num-mlus 1 "${workload[@]}" \
        --profiled-data-path "$out/mlu580-dual-profile.pkl"
    [[ -s "$out/stage-probe-selection.json" ]]
fi
run_distributed replay tp2
run_distributed replay pp2_auto
if [[ "$rank" == 0 ]]; then
    "$py" -u "$out/stage_trial.py" report
fi
