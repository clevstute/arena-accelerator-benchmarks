#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash %s [container-path-to-s3000-vocab-cost-run]\n' "${0##*/}" >&2
    printf '       bash %s --resume container-path-to-scored-stage-probe-run\n' "${0##*/}" >&2
    exit 2
}

mode=fresh
if [[ ${1:-} == --resume ]]; then
    (( $# == 2 )) || usage
    mode=resume
    shift
else
    (( $# <= 1 )) || usage
fi

cd -- "$(dirname -- "$0")"
container=arena-s3000-torch
previous="${1:-/opt/arena-s3000-build/workloads/arena-s3000-test5-4layer-vocab-cost.w0hYN5}"
log=$(mktemp "$PWD/arena-s3000-test5-stage-probe-selection-v2-XXXXXX.log")
printf 'TEST5_S3000_STAGE_PROBE_LOG %s\n' "$log"
docker start "$container" >/dev/null
docker exec -i "$container" bash -s -- "$mode" "$previous" <<'CONTAINER' 2>&1 | tee "$log"
set -euo pipefail

mode=$1
previous=$2
root=/opt/arena-s3000-build/source-2.5.0
workloads=/opt/arena-s3000-build/workloads
bundle="$workloads/arena-s3000-tp2-smoke-v1"
inputs=(benchmark.py s3000-dual-profile.pkl vocab-communication.json)
if [[ $mode == resume ]]; then
    inputs+=(stage-probe-prices.json stage-probe-selection.json replay-plan-tp2.json replay-plan-pp2_auto.json)
else
    inputs+=(tune.py)
fi
for filename in "${inputs[@]}"; do
    if [[ ! -s "$previous/$filename" ]]; then
        printf 'Missing S3000 input: %s/%s\n' "$previous" "$filename" >&2
        exit 1
    fi
done
source "$root/venv/bin/activate"
export MUSA_HOME="$root/sdk"
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu/musa:$MUSA_HOME/lib"
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$bundle:$bundle/crius-torch:$bundle/Megatron-LM"

out=$(mktemp -d "$workloads/arena-s3000-test5-stage-probe-selection-v2.XXXXXX")
printf 'TEST5_S3000_STAGE_PROBE_DIR %s\n' "$out"
printf 'TEST5_S3000_STAGE_PROBE_SOURCE %s\n' "$previous"
for filename in "${inputs[@]}"; do
    cp -- "$previous/$filename" "$out/"
done
export ARENA_S3000_PROFILE="$out/s3000-dual-profile.pkl" ARENA_TEST5_SEQ=256

cat > "$out/stage_trial.py" <<'PY'
import hashlib
import json
import math
import sys
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch


OUT = Path(__file__).resolve().parent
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


def patch_copy(name, replacements):
    path = OUT / name
    source = path.read_text(encoding="utf-8")
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"{name} does not match the previously validated S3000 test: {old!r}")
        source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")


def fix_replay_layout():
    # validate_layout() already checked that the live degrees match this value.
    source = (OUT / "benchmark.py").read_text(encoding="utf-8")
    original = '"tp_pp_dp": actual,'
    fixed = '"tp_pp_dp": degrees,'
    if source.count(fixed) == 1 and original not in source:
        return
    patch_copy("benchmark.py", [(original, fixed)])


def prepare():
    for case in PLANS:
        put(f"probe-plan-{case}.json", plan(case))
    patch_copy("tune.py", [
        ("((1, 2, 1), (layer_count // 2, layer_count // 2)),", "((1, 2, 1), (3, 1)),"),
    ])
    patch_copy("benchmark.py", [
        ("import math\n", "import math\nimport os\n"),
        ("        def train(self, *args, **kwargs):\n            self.stage",
         "        def validate_layout(self):\n            self.stage"),
        ('            self.timings = []\n            result = super().train(*args, **kwargs)',
         '            return config\n\n'
         '        def train(self, *args, **kwargs):\n'
         '            config = self.validate_layout()\n'
         '            self.timings = []\n'
         '            result = super().train(*args, **kwargs)'),
        ('    entry = Path("scripts/bench_megatron.py").resolve()',
         '    selected_trainer = TimedTrainer\n'
         '    if os.environ.get("ARENA_STAGE_PROBE") == "1":\n'
         '        from stage_trial import probe_trainer\n'
         '        selected_trainer = probe_trainer(TimedTrainer, label)\n\n'
         '    entry = Path("scripts/bench_megatron.py").resolve()'),
        ('patch.object(trainer, "Trainer", TimedTrainer)', 'patch.object(trainer, "Trainer", selected_trainer)'),
    ])
    fix_replay_layout()


def resume():
    decision = get_decision()
    for case in PLANS:
        replay = read(f"replay-plan-{case}.json")
        if (layout(replay) != PLANS[case] or replay["num_layers"] != 4 or replay["sequence_length"] != 256
                or replay["estimated_forward_backward_ms"] != decision["forward_backward_ms"][case]):
            raise RuntimeError(f"Replay plan differs from the saved selection for {case}: {replay}")
    fix_replay_layout()
    emit("RESUMED_SELECTION", decision)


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


def pp2_1f1b(stage_latencies, grad_sync, p2p, num_microbatches):
    # Same two-stage, non-overlapping timing formula as the MR-V100 stage-probe test.
    f0, b0 = stage_latencies[0]
    f1, b1 = stage_latencies[1]
    send_activation, send_gradient, exchange = p2p[0]
    stage1_work = f1 + b1
    latency = f0 + send_activation
    if num_microbatches == 1:
        latency += stage1_work
    else:
        latency += max(f0, stage1_work) + exchange
        latency += (num_microbatches - 2) * (max(f0 + b0, stage1_work) + exchange)
        latency += max(b0, stage1_work)
    return latency + send_gradient + b0 + max(grad_sync)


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
    native_tune = tuner.CriusParallelTuner.tune
    native_include = tuner.include_even_partitions
    price_rows = read("stage-probe-prices.json")
    case_by_layout = {value: case for case, value in PLANS.items()}
    scored_inputs = {}

    def covered_plans(*args, **kwargs):
        return [p for p in native_include(*args, **kwargs) if tuner.layout_key(p) in case_by_layout]

    def corrected_rules(self, *args, **kwargs):
        rules = tuner.global_configs.comm_op_insert_rules
        f_key, b_key = "all_reduce:tp:forward", "all_reduce:tp:backward"
        forward, backward = rules[f_key], rules[b_key]
        original = (forward["after_nodes"], backward["skip_first_n"], backward["interval"])
        if original not in ((["contiguous"], 4, 4), (["matmul"], 0, 2)):
            raise RuntimeError(f"Unexpected forward/backward TP rules: {original}")
        with patch.dict(rules, {
            f_key: {**forward, "after_nodes": ["matmul"]},
            b_key: {**backward, "skip_first_n": 0, "interval": 2},
        }):
            return native_tune(self, *args, **kwargs)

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
            result = pp2_1f1b(adjusted, grad_sync, p2p_data, MICROBATCHES)
        else:
            if p2p_data:
                raise RuntimeError("TP2 should have no PP boundary.")
            result = native_model(self, adjusted, grad_sync, p2p, parallelism_plan, only_forward)
        scored_inputs[case] = {"stage_inputs_ms": adjusted, "p2p_ms": p2p_data,
            "original_backward_ms": [float(row[1]) for row in stages], "estimate_ms": float(result)}
        return result

    with (
        patch.object(tuner, "include_even_partitions", covered_plans),
        patch.object(tuner.CriusParallelTuner, "tune", corrected_rules),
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
    {"prepare": prepare, "resume": resume, "prices": prices, "score": score, "report": report}[action]()
PY

workload=(--batch-size 8 --seq-len 256 --num-layers 4 --hidden-size 4096
          --num-attention-heads 32 --vocab-size 50000 --num-micro-batches 4)
torchrun=(timeout -k 15s 900s python -u -m torch.distributed.run --standalone --nnodes=1)
cd "$bundle/crius-torch"

run_benchmark() {
    local phase=$1 case=$2 label=$3
    "${torchrun[@]}" --nproc-per-node=2 "$out/benchmark.py" \
        "$out/$phase-plan-$case.json" "$label" 1 "$out/$phase-$case.json" \
        "${workload[@]}" --num-iters 7
}

if [[ $mode == resume ]]; then
    python "$out/stage_trial.py" resume
else
    python "$out/stage_trial.py" prepare
    printf 'TEST5_S3000_STAGE_PROBE_START case=tp2\n'
    ARENA_STAGE_PROBE=1 run_benchmark probe tp2 baseline
    printf 'TEST5_S3000_STAGE_PROBE_START case=pp2_auto\n'
    ARENA_STAGE_PROBE=1 run_benchmark probe pp2_auto pp_auto
    python "$out/stage_trial.py" prices

    "${torchrun[@]}" --nproc-per-node=1 "$out/stage_trial.py" score \
        --num-gpus 2 "${workload[@]}" --profiled-data-path "$ARENA_S3000_PROFILE"
fi

printf 'TEST5_S3000_STAGE_PROBE_REPLAY case=tp2\n'
ARENA_STAGE_PROBE=0 run_benchmark replay tp2 baseline
printf 'TEST5_S3000_STAGE_PROBE_REPLAY case=pp2_auto\n'
ARENA_STAGE_PROBE=0 run_benchmark replay pp2_auto pp_auto
python "$out/stage_trial.py" report
CONTAINER
