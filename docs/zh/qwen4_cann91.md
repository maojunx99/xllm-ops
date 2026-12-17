# Qwen4 在 CANN 9.1 上的 A3 算子包

适用环境为 Ascend 910_93、CANN 9.1.0、Python 3.12、PyTorch 2.10.0 和 torch_npu 2.10.0.post4。默认构建会将 Qwen4 算子安装到独立的 qwen4_transformer 目录，并将配套 wheel 安装到构建环境。保留原有的 custom_xllm_math 和 custom_transformer。

| 算子 | 来源 |
| --- | --- |
| LightningIndexerV2 及其 Metadata | 仓库锁定的 ops-transformer 子模块 814116886e |
| GenericBlockSparseAttention 及其 Metadata、TextGatedResidual | [CANN ops-transformer](https://gitcode.com/cann/ops-transformer/tree/ae8aa9fbcb43d6a89670b64d3baaec4ff96e6df7) |
| UnionSparseGen | [CANN ops-nn](https://gitcode.com/cann/ops-nn/tree/906bebbb46b0be523857bab52e9163b030329537) |

上游代码遵循各自的 CANN Open Software License Agreement。脚本在临时目录中适配 UnionSparseGen 的编译布局和 PyTorch 绑定。自定义包注册到 `torch.ops.xllm_qwen4`，避免与系统已有的 LightningIndexer 同名注册。索引和元数据须成对使用。

## 默认构建

在已初始化 CANN 和 ATB 环境的 xLLM 开发容器中，从 xLLM 根目录执行。

```bash
git submodule sync --recursive
git submodule update --init --recursive
python setup.py build
```

默认的 A3 构建在 CANN 9.1 上自动编译、安装 Qwen4 扩展。运行服务时使用同一 Python 环境。首次构建会从 GitCode 获取上表中固定版本的源码。离线构建可提前将这两份 git archive 放在 `third_party/xllm_ops/build_out/qwen4/`，无需预装 Qwen4 二进制包。

## 单独构建和自定义安装

在 xllm_ops 根目录执行。构建依赖与 build_ops_transformer.sh 一致，离线时可将同版本的 ops-transformer.tar.gz 和 ops-nn.tar.gz 两份 git archive 文件放入输出目录。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
git submodule update --init --recursive third_party/ops-transformer
out="$PWD/build_out/qwen4"
bash build_qwen4_cann91.sh "$out"
```

使用已有产物时直接从下面开始。选择新的安装目录，在启动 xLLM 的同一环境导出变量。需要保留基础 xLLM 的 LD_LIBRARY_PATH。

```bash
dest="$out/runtime"
mkdir -p "$dest"
bash "$out"/cann-ops-transformer-qwen4_linux-aarch64.run --noexec --extract="$dest/opp"
python -m pip install --no-deps --target "$dest/python" "$out"/cann_ops_transformer_qwen4-*.whl
export ASCEND_CUSTOM_OPP_PATH="$dest/opp/packages/vendors/qwen4_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$dest/python${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch, cann_ops_transformer_qwen4; print(torch.ops.xllm_qwen4.generic_block_sparse_attention)'
```

首次运行需编译 PyTorch C++ 绑定。使用与此包配套的 xLLM 分支 feat/qwen4-cann91，在 xLLM 仓库运行以下检查。

```bash
python -m pytest -q tests/python/test_qwen4_moe.py tests/python_v2/test_graph_warmup.py
```
