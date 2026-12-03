/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "aclnn_laser_attention.h"

#include <array>
#include <cstring>
#include <limits>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/pad.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/slice.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

namespace {
constexpr int64_t kTileRows = 256;
constexpr int64_t kTileWidth = 128;
constexpr int64_t kNoTailMask = std::numeric_limits<int32_t>::max();

int64_t AlignRows(int64_t rows)
{
    return (rows + kTileRows - 1) / kTileRows * kTileRows;
}

const aclTensor* DenseBnsd(const aclTensor* tensor, aclOpExecutor* executor)
{
    auto* contiguous = l0op::Contiguous(tensor, executor);
    if (contiguous == nullptr || contiguous->GetStorageShape() == contiguous->GetViewShape()) {
        return contiguous;
    }
    // External tensors may describe their underlying allocation as a flat
    // storage shape. Pad and Slice infer their shapes from the BNSD storage.
    const auto& shape = contiguous->GetViewShape();
    return executor->CreateView(contiguous, shape, shape, contiguous->GetViewStrides(), contiguous->GetViewOffset());
}

const aclTensor* SliceBnsd(const aclTensor* tensor, int64_t rows, int64_t width, aclOpExecutor* executor)
{
    const auto& shape = tensor->GetViewShape();
    if (shape.GetDim(2) == rows && shape.GetDim(3) == width) {
        return tensor;
    }
    const std::array<int64_t, 4> offsets{};
    const std::array<int64_t, 4> sizes{shape.GetDim(0), shape.GetDim(1), rows, width};
    return l0op::Slice(tensor, executor->AllocIntArray(offsets.data(), offsets.size()),
        executor->AllocIntArray(sizes.data(), sizes.size()), executor);
}

const aclTensor* PadBnsd(const aclTensor* tensor, int64_t rows, int64_t width, aclOpExecutor* executor)
{
    const auto& shape = tensor->GetViewShape();
    const auto rowPad = rows - shape.GetDim(2);
    const auto widthPad = width - shape.GetDim(3);
    const auto* contiguous = DenseBnsd(tensor, executor);
    if (contiguous == nullptr || (rowPad == 0 && widthPad == 0)) {
        return contiguous;
    }
    const std::array<int64_t, 8> padding{0, 0, 0, 0, 0, rowPad, 0, widthPad};
    const std::array<int64_t, 2> padShape{4, 2};
    const auto* values = executor->ConvertToTensor(padding.data(), padding.size(), op::DataType::DT_INT64);
    if (values == nullptr) {
        return nullptr;
    }
    const auto* paddings = l0op::Reshape(values, executor->AllocIntArray(padShape.data(), padShape.size()), executor);
    return paddings == nullptr ? nullptr : l0op::Pad(contiguous, paddings, executor);
}
} // namespace

namespace l0op {
OP_TYPE_REGISTER(LaserAttention);

aclnnStatus LaunchLaserAttention(const aclTensor* q, const aclTensor* k, const aclTensor* v,
    const aclTensor* attenMask, const aclTensor* alibiMask, const aclTensor* dropMask,
    float scale, int64_t heads, const std::string& layout, float keepProb, int64_t tail, int64_t nextTokens,
    bool highPrecision, const aclTensor* stats, const aclTensor* result, aclOpExecutor* executor)
{
    return ADD_TO_LAUNCHER_LIST_AICORE(LaserAttention, OP_INPUT(q, k, v, attenMask, alibiMask, dropMask),
        OP_OUTPUT(stats, result), OP_ATTR(scale, heads, layout, keepProb, tail, nextTokens, highPrecision));
}
} // namespace l0op

aclnnStatus aclnnLaserAttentionGetWorkspaceSize(const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* attenMaskOptional, const aclTensor* alibiMaskOptional, const aclTensor* dropMaskOptional,
    double scaleValue, int64_t headNum, char* inputLayout, double keepProb, int64_t preTokens, int64_t nextTokens,
    bool isHighPrecision, const aclTensor* softmaxLogMaxSumOut, const aclTensor* attentionOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (query == nullptr || key == nullptr || value == nullptr || inputLayout == nullptr ||
        softmaxLogMaxSumOut == nullptr || attentionOutOut == nullptr || workspaceSize == nullptr || executor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto& q = query->GetViewShape();
    const auto& k = key->GetViewShape();
    const auto& v = value->GetViewShape();
    const bool mixed = query->GetDataType() == op::DataType::DT_BF16 && value->GetDataType() == op::DataType::DT_FLOAT16;
    const bool needsPadding = q.GetDimNum() == 4 && k.GetDimNum() == 4 && v.GetDimNum() == 4 &&
        (q.GetDim(2) % kTileRows != 0 || k.GetDim(2) % kTileRows != 0 || q.GetDim(3) != kTileWidth);
    auto plan = CREATE_EXECUTOR();
    if (plan.get() == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    if (!mixed || !needsPadding) {
        const auto* queryDense = DenseBnsd(query, plan.get());
        const auto* keyDense = DenseBnsd(key, plan.get());
        const auto* valueDense = DenseBnsd(value, plan.get());
        if (queryDense == nullptr || keyDense == nullptr || valueDense == nullptr) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
        const auto rc = l0op::LaunchLaserAttention(queryDense, keyDense, valueDense, attenMaskOptional, alibiMaskOptional,
            dropMaskOptional, scaleValue, headNum, inputLayout, keepProb, preTokens, nextTokens, isHighPrecision,
            softmaxLogMaxSumOut, attentionOutOut, plan.get());
        if (rc != ACLNN_SUCCESS) {
            return rc;
        }
        *workspaceSize = plan->GetWorkspaceSize();
        plan.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const auto batch = q.GetDim(0);
    const auto qRows = q.GetDim(2);
    const auto kRows = k.GetDim(2);
    const auto width = q.GetDim(3);
    const auto excluded = preTokens == kNoTailMask ? 0 : preTokens;
    if (key->GetDataType() != op::DataType::DT_BF16 || std::strcmp(inputLayout, "BNSD") != 0 ||
        keepProb != 1.0 || attenMaskOptional != nullptr || alibiMaskOptional != nullptr || dropMaskOptional != nullptr ||
        batch <= 0 || k.GetDim(0) != batch || v.GetDim(0) != batch || headNum <= 0 || q.GetDim(1) != headNum ||
        k.GetDim(1) <= 0 || k.GetDim(1) != v.GetDim(1) || headNum % k.GetDim(1) != 0 ||
        qRows <= 0 || qRows > kNoTailMask || kRows <= 0 || kRows > kNoTailMask || v.GetDim(2) != kRows ||
        width <= 0 || width > kTileWidth || k.GetDim(3) != width || v.GetDim(3) != width ||
        excluded < 0 || excluded >= kTileRows || excluded >= kRows ||
        attentionOutOut->GetDataType() != op::DataType::DT_BF16 || attentionOutOut->GetViewShape() != q) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto paddedQ = AlignRows(qRows);
    const auto validK = kRows - excluded;
    const auto paddedK = AlignRows(validK);
    const auto tail = paddedK - validK;
    if (paddedK > kNoTailMask || headNum > kNoTailMask / batch / paddedQ) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto* queryPad = PadBnsd(query, paddedQ, kTileWidth, plan.get());
    // When an unaligned input already contains a padded suffix, crop it only
    // if necessary. The kernel masks at most one pair of padding tiles.
    const auto physicalK = kRows > paddedK ? validK : kRows;
    const auto* keyDense = DenseBnsd(key, plan.get());
    const auto* valueDense = DenseBnsd(value, plan.get());
    if (queryPad == nullptr || keyDense == nullptr || valueDense == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const auto* keyView = SliceBnsd(keyDense, physicalK, width, plan.get());
    const auto* valueView = SliceBnsd(valueDense, physicalK, width, plan.get());
    if (keyView == nullptr || valueView == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const auto* keyPad = PadBnsd(keyView, paddedK, kTileWidth, plan.get());
    const auto* valuePad = PadBnsd(valueView, paddedK, kTileWidth, plan.get());
    const auto* stats = plan->AllocTensor({batch, headNum, paddedQ}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    const auto* result = plan->AllocTensor({batch, headNum, paddedQ, kTileWidth},
        op::DataType::DT_BF16, op::Format::FORMAT_ND);
    if (keyPad == nullptr || valuePad == nullptr || stats == nullptr || result == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    const auto rc = l0op::LaunchLaserAttention(queryPad, keyPad, valuePad, nullptr, nullptr, nullptr, scaleValue, headNum,
        inputLayout, keepProb, tail == 0 ? kNoTailMask : tail, nextTokens, isHighPrecision, stats, result, plan.get());
    if (rc != ACLNN_SUCCESS) {
        return rc;
    }
    const auto* trimmed = SliceBnsd(result, qRows, width, plan.get());
    if (trimmed == nullptr || l0op::ViewCopy(trimmed, attentionOutOut, plan.get()) == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    // The dense mixed kernel has no statistics writeback. Preserve the
    // caller's statistics buffer just as the direct launch does.
    *workspaceSize = plan->GetWorkspaceSize();
    plan.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLaserAttention(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
