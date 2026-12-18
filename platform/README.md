# 昇腾 910B3 · 复现测试五

[返回平台首页](../README.md) · [节点配置](config/node.env.example) · [完整入口](tests/ascend910b3/run-test5.sh) · [对照结果](results/test5-ascend-910b3-v2.json)

以下命令都从本分支的仓库根目录执行。先用 `git rev-parse HEAD` 记下此次测试的提交。配置示例用 `cp -n` 复制，已有本地配置时会保留原文件。

## 1. 准备环境

准备一台 aarch64 Linux 主机、Docker、昇腾驱动和两张 910B3。实测每卡 64 GiB，使用 Ubuntu 22.04 ARM64 容器、CANN 8.2.RC1、Python 3.11、PyTorch 2.6.0+cpu、torch-npu 2.6.0 及 HCCL。

在配置里将 `ARENA_ASCEND_NPU_A`、`ARENA_ASCEND_NPU_B` 设为分配给本次实验的两个不同设备号，并核对驱动目录和容器名称。

```bash
cp -n platform/config/node.env.example ~/arena-ascend-node.env
# 编辑 ~/arena-ascend-node.env 后再加载
source ~/arena-ascend-node.env
docker image inspect "$ARENA_ASCEND_IMAGE" >/dev/null 2>&1 || \
  docker pull --platform linux/arm64 "$ARENA_ASCEND_IMAGE"
```

[容器脚本](scripts/create-container.sh) 在首次创建时绑定设备。已有同名容器会直接启动，改配置不会改变它的设备映射。更换卡号时使用新的容器名。入口会在容器内安装依赖并编译数据集扩展，需能访问所用的包源。

## 2. 运行与定位输出

在宿主机执行。程序先采集算子与通信数据，然后列出规划器产生的候选，依次测量、选型并运行真实训练。

```bash
bash platform/tests/ascend910b3/run-test5.sh
```

**在容器内**查看 `TEST5_ASCEND_STAGE_PROBE_DIR` 指向的目录。宿主机日志由 `TEST5_ASCEND_STAGE_PROBE_LOG` 给出。用 `TEST5_ASCEND_STAGE_PROBE_CANDIDATES` 核对是否覆盖 TP2、PP2 [3,1] 和 PP2 [2,2]。缺少任一布局时，复跑的候选集合就与本报告不同。

已有同机同负载的采样时，可在上方命令后追加 `--profile-dir /path/in/container`，目录内需包含 `profile-ascend.pkl` 及 `vocab-communication.json`。

要将三份汇总文件复制到宿主机，请把 `/path/in/container` 替换为本次输出的结果目录，再运行以下命令。

```bash
(
  set -e
  out=$(mktemp -d "$HOME/test5-ascend910b3.XXXXXX")
  for f in stage-probe-prices.json stage-probe-selection.json stage-probe-result.json; do
    docker cp "$ARENA_ASCEND_CONTAINER:/path/in/container/$f" "$out/"
  done
  printf 'Results saved in %s\n' "$out"
)
```

## 3. 核对这次运行

| 检查项 | 查看位置 | 本次报告的对照值 |
| --- | --- | --- |
| TP2 激活通信 | 日志中的 `TEST5_ASCEND_STAGE_PROBE_GRAPH_COUNTS` | 每个进程每步前向 32 次、反向 36 次 |
| 评分输入 | `stage-probe-prices.json` | 每个候选都有分阶段的反向耗时 |
| 训练验证前的选择 | `stage-probe-selection.json` 的 `selected_before_training` | `pp2_uniform` |
| 前反向排名 | `stage-probe-result.json` 的 `ranking_matches` | `true` |
| 完整训练步 | 比较 `measured` 下各方案的 `full_step_ms` | `pp2_uniform` 最短，222.30 ms |

每个候选的训练回放都应预热 2 步、计时 5 步，并通过两张卡各 7 次优化器更新的校验。若排名变化，先核对候选、工作负载、通信方式及采样来源，保留本轮结果与日志。耗时会随机器状态变化。

## 实现与结果来源

[容器内流程](tests/ascend910b3/in-container.sh) · [候选生成](tests/ascend910b3/tune.py) · [阶段探针及评分](tests/ascend910b3/stage_trial.py) · [训练回放](tests/ascend910b3/replay.py)

实测来自 2026 年 12 月 11 日的三候选 v2 脚本。整理后的入口尚待双卡复跑。本轮复用了同负载的 HCCL 采样。
