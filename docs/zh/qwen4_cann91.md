# Qwen4 在 CANN 9.1 上的 A3 算子包

适用环境为 Ascend 910_93、CANN 9.1.0、Python 3.12、PyTorch 2.10.0 和 torch_npu 2.10.0.post4。默认构建将六个 Qwen4 算子和已有算子一起打包到 custom_transformer，保留 custom_xllm_math。构建脚本会为 Qwen4 安装独立的 PyTorch 绑定 cann_ops_transformer_qwen4。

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

## 运行与验证

在启动脚本中加载 CANN 和 ATB 后，执行以下命令，再启动 xLLM。CANN 9.1 在已有 FLA 自定义算子路径的环境中需要显式加载标准 custom_transformer 环境，才能发现 AICPU 元数据内核。

```bash
source "$ASCEND_OPP_PATH/vendors/custom_transformer/bin/set_env.bash"
```

如果此前使用了独立的 qwen4_transformer 设备包，请在干净的容器中验证，避免旧路径优先加载。首次运行需编译 PyTorch C++ 绑定。使用配套的 xLLM 分支 feat/qwen4-cann91，在 xLLM 仓库运行检查。

```bash
python -m pytest -q tests/python/test_qwen4_moe.py tests/python_v2/test_graph_warmup.py
```

## 单独构建算子包

从 xllm-ops 根目录执行以下命令。使用同一套打包和安装逻辑，产物在 `third_party/ops-transformer/build_out/` 中。

```bash
git submodule update --init --recursive third_party/ops-transformer
bash build_ops_transformer.sh --soc=ascend910_93 build
bash build_ops_transformer.sh --soc=ascend910_93 install
```
