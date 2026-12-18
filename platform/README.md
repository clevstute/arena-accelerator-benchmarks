# 寒武纪 MLU580 · 复现测试五

[返回平台首页](../README.md) · [节点配置](config/node.env.example) · [完整入口](tests/mlu580/run-test5.sh) · [对照结果](results/test5-mlu580-9530790.json)

以下命令都从本分支的仓库根目录执行。先用 `git rev-parse HEAD` 记下此次测试的提交。配置示例用 `cp -n` 复制，已有本地配置时会保留原文件。

## 1. 准备环境

准备两台互通的 x86-64 Linux 主机，每台使用一张 MLU580。两端检出同一提交，运行 `git rev-parse HEAD` 核对。实测使用驱动 6.2.10、CNToolkit 3.15.7、CNRT 6.14.1、CNNL 1.28.6、CNCL 1.25.0、Python 3.10、PyTorch 2.4.0+cpu 和 torch_mlu 1.22.2+torch2.4.0。

两台各自编辑配置，`ARENA_MLU_NODE_RANK` 分别填 0、1。`ARENA_MLU_MASTER_ADDR` 都填 0 号主机的内网地址。`ARENA_MLU_NET_IFACE` 填本机网卡。采样默认用 29644–29645 端口，测试用 29664–29667。

```bash
cp -n platform/config/node.env.example ~/arena-mlu-node.env
# 编辑 ~/arena-mlu-node.env 后再加载
source ~/arena-mlu-node.env
```

本轮复用了两台主机各自的 Python 环境，另行编译了当前提交中的 Megatron 数据集扩展。若已有兼容的 PyTorch、torch_mlu、pybind11 和 C++ 编译环境，可按下例让 Python 优先加载本次检出的两个源码目录。将第一行路径换成本机虚拟环境的路径。

```bash
source /path/to/.venv/bin/activate
export ARENA_MLU_PYTHON="$VIRTUAL_ENV/bin/python"
export PYTHONPATH="$PWD/crius-torch:$PWD/Megatron-LM"
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
(cd Megatron-LM && "$ARENA_MLU_PYTHON" setup.py build_ext --inplace)
```

如需新建环境，两边都准备匹配的 wheel 和 C++ 编译环境，再把下方路径换成本机文件。

```bash
bash platform/scripts/setup-venv.sh /path/to/torch_mlu-1.22.2+torch2.4.0-cp310-cp310-linux_x86_64.whl
```

## 2. 运行与定位输出

采样和训练是两次双机操作。每次都先在 0 号主机启动，再立即到 1 号启动同一命令。两边都完成采样后，再开始训练。

```bash
bash platform/tests/mlu580/build-profile.sh
```

检查 0 号主机的 `Profile ready at` 输出。如果已有同名采样文件，脚本会保留旧文件，并打印新文件的路径。要用新采样，在 0 号主机把 `ARENA_MLU_PROFILE` 导出为该绝对路径。若已有相同模型与跨机拓扑的采样文件，也可直接指定它并跳过采样。

```bash
bash platform/tests/mlu580/run-test5.sh
```

两边分别输出 `TEST5_MLU_STAGE_PROBE_DIR`。**在 0 号主机**打开该行末尾的目录查看汇总。两台各自的目录保留分阶段日志。

## 3. 核对这次运行

| 检查项 | 查看位置 | 本次报告的对照值 |
| --- | --- | --- |
| TP2 激活通信 | 日志中的 `TEST5_MLU_STAGE_PROBE_GRAPH_COUNTS` | 每个进程每步前向 32 次、反向 36 次 |
| 评分输入 | `stage-probe-prices.json` | 每个候选都有分阶段的反向耗时 |
| 训练验证前的选择 | `stage-probe-selection.json` 的 `selected_before_training` | `pp2_auto` |
| 前反向排名 | `stage-probe-result.json` 的 `ranking_matches` | `true` |
| 完整训练步 | 比较 `measured` 下各方案的 `full_step_ms` | `pp2_auto` 最短，488.98 ms |

每个候选的训练回放都应预热 2 步、计时 5 步，并通过两张卡各 7 次优化器更新的校验。若排名变化，先核对候选、工作负载、通信方式及采样来源，保留本轮结果与日志。耗时会随机器状态变化。

## 实现与结果来源

[双节点配置](tests/mlu580/common.sh) · [离线采样](tests/mlu580/collect_profile.py) · [阶段探针、评分和回放](tests/mlu580/stage_trial.py)

本次使用[提交 9530790](https://github.com/clevstute/arena-accelerator-benchmarks/tree/9530790ad6deb9519b85eed886ab7437c26feed4)，两台主机重新采样后执行仓库中的训练入口。[汇总数据](results/test5-mlu580-9530790.json) 对应 `stage-probe-result.json`。[0 号主机汇总的复跑记录](results/test5-mlu580-9530790-evidence-rank0.json) 包含两个进程的探针样本、通信计数、评分输入、训练前选型和逐步计时。`rank_records` 只记录 0 号进程的本地检查。两端的验证通过后，回放才会输出每步较长的耗时。

### 离线复核

从仓库根目录执行以下命令，可用 Python 3.10 或更高版本核对阶段探针哈希、每步样本和吞吐，无需连接 MLU。回放计时的单位是秒，探针的单位是毫秒。脚本会在临时目录重新生成报告并与本次提交的结果逐项比较。

```bash
python3 - <<'PY'
import hashlib, json, runpy, shutil, subprocess, sys, tempfile
from pathlib import Path

root = Path("platform/results")
ev = json.loads((root / "test5-mlu580-9530790-evidence-rank0.json").read_text())
result = json.loads((root / "test5-mlu580-9530790.json").read_text())
trial = Path("platform/tests/mlu580/stage_trial.py")
assert hashlib.sha256(trial.read_bytes()).hexdigest() == ev["trial_sha256"]
assert ev["graph_counts"] == [{"forward": 32, "backward": 36}]
phase_prices = runpy.run_path(str(trial))["phase_prices"]
for case in ("tp2", "pp2_auto"):
    probes = ev["files"]["probe-" + case + "-both-ranks.json"]
    assert phase_prices(case, probes) == ev["files"]["stage-probe-prices.json"][case]
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    shutil.copyfile(trial, out / trial.name)
    for name in ("stage-probe-selection", "stage-probe-prices", "replay-tp2", "replay-pp2_auto"):
        filename = name + ".json"
        data = ev["files"][filename]
        (out / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    subprocess.run([sys.executable, str(out / trial.name), "report"], check=True)
    received = json.loads((out / "stage-probe-result.json").read_text())
    assert received == ev["files"]["stage-probe-result.json"] == result
print("MLU580 result verified")
PY
```

早期 v1 的[实测记录](https://github.com/clevstute/arena-accelerator-benchmarks/blob/9530790ad6deb9519b85eed886ab7437c26feed4/platform/results/test5-mlu580-stage-probe.json)和[通信计数审计](results/test5-mlu580-tp-count-audit.json)供追溯。本轮表格仅使用 9530790 的复跑结果。
