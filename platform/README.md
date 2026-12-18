# 天数智芯 MR-V100 · 复现测试五

[返回平台首页](../README.md) · [节点配置](config/node.env.example) · [完整入口](tests/mr-v100/run-test5.sh) · [对照结果](results/test5-mr-v100-368e096.json)

以下命令都从本分支的仓库根目录执行。先用 `git rev-parse HEAD` 记下此次测试的提交。配置示例用 `cp -n` 复制，已有本地配置时会保留原文件。

## 1. 准备环境

在同一台 Linux 主机上准备两张 MR-V100、Docker、Python 3、CoreX 5.0.0 驱动和设备权限。容器使用 Ubuntu 24.04、Python 3.12、PyTorch 2.10.0。核对 `ARENA_MR_DRIVER_DIR` 下有 `libcuda.so*`、`libixthunk.so*` 与 `libixml.so*`。将 `ARENA_MR_TRIAL_DIR` 指向可写工作目录。

```bash
ls -l /dev/iluvatar0 /dev/iluvatar1 /dev/itrctl
cp -n platform/config/node.env.example ~/arena-mrv100-node.env
# 编辑 ~/arena-mrv100-node.env 后再加载
source ~/arena-mrv100-node.env
docker image inspect "$ARENA_MR_IMAGE" >/dev/null 2>&1 || docker pull "$ARENA_MR_IMAGE"
```

[源码准备脚本](scripts/prepare-source.sh) 会复制两套源码，安装 sentencepiece 0.2.1、pybind11 2.13.6 并编译数据集扩展。请确保容器能安装所需依赖，缺少编译器或 Python 头文件时脚本会调用 APT。

## 2. 运行与定位输出

执行下面的完整入口。它会自动依次运行基础对照、通信计数检查、阶段诊断、探针选型和正式训练验证。

```bash
bash platform/tests/mr-v100/run-test5.sh
```

**查看最后输出的 `TEST5_MR_STAGE_PROBE_DIR`**，该目录在宿主机上。`TEST5_MR_T1_LOG_DIR` 指向分步日志。`platform/scripts/run-test5.sh` 由完整入口内部调用，单独运行只会完成前置对照。

首次测试建议完整运行。已有同机同负载的阶段诊断时，可使用 `bash platform/tests/mr-v100/run-test5.sh --stage-diagnosis /path/to/diagnosis`。该目录的 `source-directory.txt` 需要仍指向可读的工作区。

## 3. 核对这次运行

| 检查项 | 查看位置 | 本次报告的对照值 |
| --- | --- | --- |
| TP2 激活通信 | 结果目录中的 `tp-counts.json` | 每个进程每步前向 32 次、反向 36 次 |
| 评分输入 | `stage-probe-prices.json` | 每个候选都有分阶段的反向耗时 |
| 训练验证前的选择 | `stage-probe-selection.json` 的 `selected_before_training` | `tp2` |
| 前反向排名 | `stage-probe-result.json` 的 `ranking_matches` | `true` |
| 完整训练步 | 比较 `measured` 下各方案的 `full_step_ms` | `tp2` 最短，581.61 ms |

每个候选的训练回放都应预热 2 步、计时 5 步，并通过两张卡各 7 次优化器更新的校验。若排名变化，先核对候选、工作负载、通信方式及采样来源，保留本轮结果与日志。耗时会随机器状态变化。

## 实现与结果来源

[基础采样及对照](scripts/arena-iluvatar-test5-4layer-vocab-cost.sh) · [通信计数](tests/mr-v100/verify_rule_scores.py) · [阶段探针及评分](tests/mr-v100/arena_mr_stage_probe.py) · [训练回放的启动顺序](tests/mr-v100/stage-probe.sh)

已用[提交 368e096](https://github.com/clevstute/arena-accelerator-benchmarks/tree/368e096111840aa12634e9b11c3bd0dc632fd510) 在双卡复跑。当前正式运行路径沿用该版本的源码和脚本。
