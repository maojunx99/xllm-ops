#!/usr/bin/env bash
# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Extend the standard custom_transformer package in a temporary source tree.
# Only the PyTorch bindings need a separate namespace on CANN 9.1.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
base="$root/third_party/ops-transformer"
base_ops=${1:?Pass the standard operator list from build_ops_transformer.sh}
shift
out="$root/build_out/qwen4"
mkdir -p "$out"
out=$(realpath "$out")
work=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
transformer=ae8aa9fbcb43d6a89670b64d3baaec4ff96e6df7
nn=906bebbb46b0be523857bab52e9163b030329537
ops=generic_block_sparse_attention,generic_block_sparse_attention_metadata,text_gated_residual,union_sparse_gen,lightning_indexer_v2,lightning_indexer_v2_metadata

# Allow offline builds with git archives made from the same two revisions.
extract_ops() {
    local project=$1 revision=$2 archive="$out/$1.tar.gz"
    shift 2
    if [[ ! -e "$archive" ]]; then
        git init -q "$work/$project"
        git -C "$work/$project" fetch --depth=1 \
            "https://gitcode.com/cann/$project.git" "$revision"
        git -C "$work/$project" archive --format=tar.gz "$revision" "$@" > "$work/$project.tar.gz"
        mv "$work/$project.tar.gz" "$archive"
    fi
    if [[ $(gzip -dc "$archive" | { git get-tar-commit-id; cat >/dev/null; }) != "$revision" ]]; then
        echo "Unexpected upstream revision in $archive" >&2
        exit 1
    fi
    tar -xzf "$archive" "$@"
}

mkdir "$work/src"
cd "$work/src"
tar -C "$base" --exclude='./.git' --exclude='./build' --exclude='./build_out' \
    --exclude='./output' --exclude='./attention/generic_block_sparse_attention*' \
    --exclude='./torch_extension/build' --exclude='./torch_extension/dist' -cf - . | tar -xf -
extract_ops ops-transformer "$transformer" attention/generic_block_sparse_attention \
    attention/generic_block_sparse_attention_metadata mhc/text_gated_residual
extract_ops ops-nn "$nn" index/union_sparse_gen

# Apply only to the pinned sources in this temporary build directory.
GIT_CEILING_DIRECTORIES="$work" git apply --ignore-space-change \
    "$root/scripts/text_gated_residual_decode.patch"

# ops-nn keeps ACLNN at the top level and has one tiler per architecture.
# Use ops-transformer's op_host layout and compile only the arch22 tiler.
mv index/union_sparse_gen attention/
u=attention/union_sparse_gen
cp mhc/text_gated_residual/CMakeLists.txt "$u/"
mv "$u/op_api" "$u/op_host/"
sed -i 's|\.\./op_host/|../|g' "$u"/op_host/op_api/*.{cpp,h}
echo '#include "arch22/union_sparse_gen_tiling.cpp"' > "$u/op_host/union_sparse_gen_tiling.cpp"
cat > "$u/op_host/CMakeLists.txt" <<'CMAKE'
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE union_sparse_gen_def.cpp)
endif()
add_modules_sources(OPTYPE union_sparse_gen ACLNNTYPE aclnn_exclude)
add_ops_compile_options(OP_NAME UnionSparseGen OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations)
CMAKE

# Use the same lazy ACLNN loader and torch.library as the GBSA extension.
sed -i -e 's/cann_ops_nn/cann_ops_transformer/g' \
    -e 's|csrc/union_sparse_gen.cpp|csrc/attention/union_sparse_gen.cpp|' \
    -e 's/"union_sparse_gen_launch")/"union_sparse_gen_launch", category="attention")/' \
    "$u/torch_extension/union_sparse_gen.py"
sed -i -e 's/cann_ops_nn/cann_ops_transformer/g' \
    -e '/#include "aclnnop\/aclnn_union_sparse_gen.h"/d' "$u/torch_extension/csrc/union_sparse_gen.cpp"
echo 'from .union_sparse_gen import union_sparse_gen' > "$u/torch_extension/__init__.py"
sed -i 's/from cann_ops_transformer.utils.arg_check/from ..utils.arg_check/' \
    torch_extension/cann_ops_transformer/op_builder/builder.py

# The 9.1 package already registers the LightningIndexer schemas.
# Use an independent dispatcher namespace even if both wheels are imported.
sed -i 's/Library("cann_ops_transformer",/Library("xllm_qwen4",/g' \
    torch_extension/cann_ops_transformer/op_builder/builder.py
sed -i 's/cann_ops_transformer::/xllm_qwen4::/g;s/torch.ops.cann_ops_transformer\b/torch.ops.xllm_qwen4/g' \
    torch_extension/cann_ops_transformer/{__init__,op_builder/builder}.py \
    attention/{generic_block_sparse_attention,lightning_indexer_v2,union_sparse_gen}/torch_extension/*.py \
    mhc/text_gated_residual/torch_extension/*.py
sed -i 's/TORCH_LIBRARY_IMPL(cann_ops_transformer,/TORCH_LIBRARY_IMPL(xllm_qwen4,/' \
    attention/union_sparse_gen/torch_extension/csrc/union_sparse_gen.cpp

bash build.sh --torch_extension_only --vendor_name=qwen4 --ops="$ops"
# Package the original Python bindings and all device kernels together.
# The Qwen4 bindings are installed separately by install_artifacts.
cp build_out/cann_ops_transformer_qwen4-*.whl "$work/"
rm -f torch_extension/dist/cann_ops_transformer_qwen4-*.whl
cp "$base"/build_out/cann_ops_transformer_custom-*.whl torch_extension/dist/
bash build.sh --pkg --ops="$base_ops,$ops" "$@"
cp build_out/cann-ops-transformer-custom_linux-aarch64.run "$work"/cann_ops_transformer_qwen4-*.whl "$base/build_out/"
