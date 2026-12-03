/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef XLLM_OPS_ACLNN_LASER_ATTENTION_H_
#define XLLM_OPS_ACLNN_LASER_ATTENTION_H_

#include "aclnn/acl_meta.h"

extern "C" {
__attribute__((visibility("default"))) aclnnStatus aclnnLaserAttentionGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* attenMaskOptional, const aclTensor* alibiMaskOptional, const aclTensor* dropMaskOptional,
    double scaleValue, int64_t headNum, char* inputLayout, double keepProb, int64_t preTokens, int64_t nextTokens,
    bool isHighPrecision, const aclTensor* softmaxLogMaxSumOut, const aclTensor* attentionOutOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnLaserAttention(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

#endif  // XLLM_OPS_ACLNN_LASER_ATTENTION_H_
