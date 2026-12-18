# 摩尔线程 MTT S3000 · 复现测试五

[返回平台首页](../README.md) · [节点配置](config/node.env.example) · [完整入口](tests/s3000/run-test5.sh) · [对照结果](results/test5-s3000-1dd7449.json)

以下命令都从本分支的仓库根目录执行。先用 `git rev-parse HEAD` 记下此次测试的提交。配置示例用 `cp -n` 复制，已有本地配置时会保留原文件。

## 1. 准备环境

需要一台有两张 MTT S3000 的 Linux 主机，以及一个已能运行双卡 PyTorch 的 Docker 容器。入口会启动已有容器并编译数据集扩展。驱动、SDK 和 PyTorch 需事先安装。

| 环境 | 真机使用的配置 |
| --- | --- |
| 宿主机 | x86-64 Ubuntu 20.04.6，两张 S3000 各 32 GiB |
| 容器 | Ubuntu 22.04，MUSA SDK 4.3.0（CC 2.1），muDNN 3.1.0 |
| 训练框架 | Python 3.10，源码构建的 PyTorch 2.5.0 和 torch_musa 2.5.0 |
| 扩展依赖 | make、g++、Python 开发头文件、pybind11、sentencepiece、psutil |

`ARENA_S3000_CONTAINER` 默认是 `arena-s3000-torch`。构建根目录默认是容器内的 `/opt/arena-s3000-build/source-2.5.0`，其中的 `venv/` 和 `sdk/` 可通过配置分别指定。宿主机可先确认两张卡可见，再核对容器名称。

```bash
mthreads-gmi
cp -n platform/config/node.env.example ~/arena-s3000-node.env
# 编辑 ~/arena-s3000-node.env 后再加载
source ~/arena-s3000-node.env
docker container inspect "$ARENA_S3000_CONTAINER" --format '{{.Name}}'
```

若宿主机的 `mcc` 报缺少 GLIBC 2.34，先核对容器内环境。实测将编译、设备检查和训练都放在 Ubuntu 22.04 容器中。

## 2. 运行与定位输出

在宿主机执行。入口会复制本分支源码、检查两张设备、采集算子和通信耗时，然后分别测量各阶段耗时、选型并验证训练。

```bash
bash platform/tests/s3000/run-test5.sh
```

**在容器内**查看 `TEST5_S3000_STAGE_PROBE_DIR` 指向的结果目录。宿主机日志位置由 `TEST5_S3000_STAGE_PROBE_LOG` 给出。设备检查通过时，日志中可见 `TEST5_S3000_ENV` 和 `devices=2`。

已有同机同负载的采样时，可在上方命令后追加 `--profile-dir /path/in/container`，指定同时含有 `s3000-dual-profile.pkl` 和 `vocab-communication.json` 的容器内目录。

要将结果复制到宿主机，请把 `/path/in/container` 替换为本次输出的结果目录，再运行以下命令。

```bash
(
  set -e
  out=$(mktemp -d "$HOME/test5-s3000.XXXXXX")
  docker cp "$ARENA_S3000_CONTAINER:/path/in/container/." "$out/"
  printf 'Results saved in %s\n' "$out"
)
```

## 3. 核对这次运行

| 检查项 | 查看位置 | 本次报告的对照值 |
| --- | --- | --- |
| TP2 激活通信 | 日志中的 `TEST5_S3000_STAGE_PROBE_GRAPH_COUNTS` | 每个进程每步前向 32 次、反向 36 次 |
| 评分输入 | `stage-probe-prices.json` | 每个候选都有分阶段的反向耗时 |
| 训练验证前的选择 | `stage-probe-selection.json` 的 `selected_before_training` | `pp2_auto` |
| 前反向排名 | `stage-probe-result.json` 的 `ranking_matches` | `true` |
| 完整训练步 | 比较 `measured` 下各方案的 `full_step_ms` | `pp2_auto` 最短，1,751.73 ms |

表中耗时来自一轮双卡对照。每个候选的训练回放都应预热 2 步、计时 5 步，并通过两张卡各 7 次优化器更新的校验。若排名变化，先核对候选、工作负载、通信方式及采样来源，保留本轮结果与日志。耗时会随机器状态变化。

## 实现与结果来源

[容器内流程](tests/s3000/in-container.sh) · [算子采样](tests/s3000/profile_workload.py) · [阶段探针及评分](tests/s3000/stage_trial.py) · [训练回放](tests/s3000/benchmark.py)

本次在双 S3000 上运行[提交 1dd7449 的入口](https://github.com/clevstute/arena-accelerator-benchmarks/blob/1dd7449757cbbe473e1ad3d116455e1bc7c7376a/platform/tests/s3000/run-test5.sh)。[实测数据](results/test5-s3000-1dd7449.json) 保存了本轮 `stage-probe-result.json` 的内容，包括评分输入、选型结果和两个候选各 5 步的耗时。通信计数和参数更新次数请在运行日志中核对。
