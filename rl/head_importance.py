import numpy as np


def compute_head_importance(attention_stats):
    '''
    Attention 통계를 기반으로 각 헤드의 중요도 점수 계산

    Returns:
        importance_scores: dict {
            'layer_idx': {
                'head_idx': float # 0~1 사이의 중요도 점수
            }
        }
    '''
    importance_scores = {}

    # 전체 통계값 수집
    all_entropies = []
    all_mean_attentions = []
    all_sparsities = []

    for layer_idx in attention_stats:
        for head_idx in attention_stats[layer_idx]:
            stats = attention_stats[layer_idx][head_idx]
            all_entropies.append(stats['entropy'])
            all_mean_attentions.append(stats['mean_attention'])
            all_sparsities.append(stats['sparsity'])

    # Min-Max Normalization
    entropy_min, entropy_max = np.min(all_entropies), np.max(all_entropies)
    attn_min, attn_max = np.min(all_mean_attentions), np.max(all_mean_attentions)
    sparsity_min, sparsity_max = np.min(all_sparsities), np.max(all_sparsities)

    # 각 헤드의 중요도 점수 계산
    for layer_idx in attention_stats:
        importance_scores[layer_idx] = {}

        for head_idx in attention_stats[layer_idx]:
            stats = attention_stats[layer_idx][head_idx]

            # Normalize each metric to [0,1]
            norm_entropy = (stats['entropy'] - entropy_min) / (entropy_max - entropy_min + 1e-10)
            norm_mean_attn = (stats['mean_attention'] - attn_min) / (attn_max - attn_min + 1e-10)
            norm_sparsity = (stats['sparsity'] - sparsity_min) / (sparsity_max - sparsity_min + 1e-10)

            # 중요도 점수 계산(가중 평균)
            importance = (
                0.4 * norm_entropy +
                0.4 * norm_mean_attn +
                0.2 * (1 - norm_sparsity)
            )

            importance_scores[layer_idx][head_idx] = importance

    return importance_scores