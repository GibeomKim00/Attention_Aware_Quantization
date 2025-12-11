import argparse
import torch
import logging
import random
import os
import json
import datetime

import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from methods.perplexity import perplexity_standard
from methods.accuracy import accuracy_standard

from quant.same_bit_quantize import quantize_uniform
from quant.quantize import quantize_model_headwise

from rl.analyize_pattern import extract_attention_patterns
from rl.head_importance import compute_head_importance
from rl.rl_env import HighLevelEnvironment, LowLevelEnvironment 
from rl.rl_policy import HighLevelPolicy, LowLevelPolicy
from rl.rl_reward import RewardCalculator
from rl.rl_training import hierarchical_rl_training

from dataset_loader.loader import loading
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


LAYER_MIN_BITS = 2  
LAYER_MAX_BITS = 8

HEAD_MIN_BITS = 0 
HEAD_MAX_BITS = 16


def set_seed(seed):
    """
    재현성을 위한 모든 random seed 설정
    
    Args:
        seed: int, random seed 값
    """
    # Python random seed
    random.seed(seed)
    
    # NumPy random seed
    np.random.seed(seed)
    
    # PyTorch random seed (CPU)
    torch.manual_seed(seed)
    
    # PyTorch random seed (GPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # multi-GPU
    
    # PyTorch deterministic 설정
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Python hash seed (환경 변수)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"✓ Random seed set to {seed} for reproducibility")


def main():
    parser = argparse.ArgumentParser(description="GPT-2 Head-wise Quantization")
    parser.add_argument("--dataset", type=str, required=True,
                        help="[wikitext2, wikitext103, ptb, lambada]")
    parser.add_argument("--model", type=str, default="gpt2-medium",
                        help="[gpt2-medium]")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="The number of tokens a model processes at once")
    parser.add_argument("--eval_type", type=str, required=True,
                        help="[ppl, acc]")
    parser.add_argument("--total_bit_budget", type=float, default=4.0,
                        help="Total average bit budget (e.g., 4.0)")
    parser.add_argument("--min_bits", type=int, default=2,
                        help="Minimum bits per head")
    parser.add_argument("--max_bits", type=int, default=16,
                        help="Maximum bits per head")
    parser.add_argument("--num_attention_samples", type=int, default=100,
                        help="Number of samples for attention patter extraction")
    parser.add_argument("--uniform_quant", action='store_true',
                        help='Enable uniform quantization (all heads same bits)')
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit the number of samples for quick debugging (e.g., 100)")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()

    set_seed(args.seed)

    results_dir = './results'
    os.makedirs(results_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename_base = f"{args.dataset}_{args.total_bit_budget}bit_{args.eval_type}_{timestamp}"

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("\nLoading model")
    model = GPT2LMHeadModel.from_pretrained(args.model)
    model.to(device)

    print("\nLoading test dataset...")
    test_dataset = loading(args.dataset, 'train', num_samples=10000)

    print("\nLoading tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token   # 패딩 토큰을 eos_token으로 사용

    
    # baseline model 평가
    print("\n" + "="*70)
    print("BASELINE MODEL EVALUATION")
    print("="*70)
    if args.eval_type == 'ppl':
        baseline_perplexity = perplexity_standard(
            model, test_dataset, tokenizer, device, 
            args.max_length, stride=512
        )
        print("\n" + "="*70)
        print(f"Baseline Perpelxity: {baseline_perplexity:.4f}")
        print("="*70)
    elif args.eval_type == 'acc':
        baseline_accuracy = accuracy_standard(
            model, test_dataset, tokenizer, device
        )
        print("\n" + "="*70)
        print(f"Baseline Accuracy: {baseline_accuracy:.4f}")
        print("="*70)
    else:
        logging.error(f"There is no {args.eval_type}")
        exit()
    
    # ===== Quantization with same bits for each head =====
    if args.uniform_quant:
        print("Quantizing model with uniform bits...")
        for bits in [2, 4, 8, 16]:
            quantized_model = quantize_uniform(model, bits, device)

            print("\nEvaluating uniformly quantized model...")
            if args.eval_type == 'ppl':
                uniform_metric = perplexity_standard(
                    quantized_model, test_dataset, tokenizer, device,
                    args.max_length, stride=512
                )
            elif args.eval_type == 'acc':
                uniform_metric = accuracy_standard(
                    quantized_model, test_dataset, tokenizer, device
                )
                
            # 메모리 해제
            del quantized_model
            torch.cuda.empty_cache()
            print("\n" + "="*70)
            print("UNIFORM QUANTIZATION RESULTS")
            print("="*70)
            print(f"{args.eval_type}: {uniform_metric:.4f}")
            print(f"Uniform bits: {bits}")
            print("="*70)
        
        exit(0)

    # ====== Attention Pattern 추출 =====
    print("\n" + "="*70)
    print("EXTRACTING ATTENTION PATTERNS")
    print("="*70)

    # 강화학습을 통해 헤드별 최적의 비트수 할당
    attention_stats = extract_attention_patterns(
        model, test_dataset, tokenizer, device, 
        num_samples=args.num_attention_samples
    )
    print("✓ Attention pattern extraction completed!")


    # ===== 헤드 중요도 계산 =====
    print("\n" + "="*70)
    print("COMPUTING HEAD IMPORTANCE")
    print("="*70)

    importance_scores = compute_head_importance(attention_stats)

    # 중요도 분포 출력(디버깅용)
    all_scores = []
    for layer_idx in importance_scores:
        for head_idx in importance_scores[layer_idx]:
            all_scores.append(importance_scores[layer_idx][head_idx])

    print(f"Importance score statistics: ")
    print(f"    Mean: {np.mean(all_scores):.4f}")
    print(f"    Std: {np.std(all_scores):.4f}")
    print(f"    Min: {np.min(all_scores):.4f}")
    print(f"    Max: {np.max(all_scores):.4f}")
    print("✓ Head importance computation completed!")
    

    # ========== Hierarchical Environment 초기화 ==========
    print("\n" + "="*60)
    print("INITIALIZING HIERARCHICAL RL ENVIRONMENTS")
    print("="*60)

    high_level_env = HighLevelEnvironment(
        model=model,
        importance_scores=importance_scores,
        total_bit_budget=args.total_bit_budget,
        min_bits=LAYER_MIN_BITS,
        max_bits=LAYER_MAX_BITS
    )
    print(f"✓ High-Level Environment initialized")
    print(f"  - Num layers: {high_level_env.num_layers}")
    print(f"  - Total bit budget: {args.total_bit_budget}")
    print(f"  - State shape: (num_layers={high_level_env.num_layers}, 3)")


    # Low-Level Environments (각 레이어마다 하나씩)
    low_level_envs = {}
    for layer_idx in range(model.config.n_layer):
        low_level_envs[layer_idx] = LowLevelEnvironment(
            layer_idx=layer_idx,
            importance_scores=importance_scores[layer_idx],
            layer_bit_budget=args.total_bit_budget,  # 초기값, 나중에 High-Level이 업데이트
            num_heads=model.config.n_head,
            min_bits=HEAD_MIN_BITS,
            max_bits=HEAD_MAX_BITS
        )
    print(f"✓ Low-Level Environments initialized")
    print(f"  - Num environments: {len(low_level_envs)}")
    print(f"  - Heads per layer: {model.config.n_head}")
    print(f"  - State shape per layer: (num_heads={model.config.n_head}, 3)")


    high_level_policy = HighLevelPolicy(
        num_layers=model.config.n_layer,
        state_dim=3,
        hidden_dim=128,
        min_bits=LAYER_MIN_BITS,
        max_bits=LAYER_MAX_BITS
    ).to(device)
    print(f"✓ High-Level Policy initialized")
    print(f"  - Parameters: {sum(p.numel() for p in high_level_policy.parameters()):,}")


    # Low-Level Policies (모든 레이어가 같은 policy 공유)
    low_level_policy = LowLevelPolicy(
        num_heads=model.config.n_head,
        state_dim=3,
        hidden_dim=128,
        min_bits=HEAD_MIN_BITS,
        max_bits=HEAD_MAX_BITS
    ).to(device)
    print(f"✓ Low-Level Policy initialized")
    print(f"  - Parameters: {sum(p.numel() for p in low_level_policy.parameters()):,}")
    print(f"  - Shared across all {model.config.n_layer} layers")


    # ========== Reward Calculator 초기화 ==========
    print("\n" + "="*60)
    print("INITIALIZING REWARD CALCULATOR")
    print("="*60)

    reward_calculator = RewardCalculator(
        baseline_metric=baseline_perplexity if args.eval_type == 'ppl' else baseline_accuracy,
        target_bit_budget=args.total_bit_budget,
        eval_type=args.eval_type,
        alpha=0.7,  # 성능 가중치
        beta=0.3    # 예산 가중치
    )
    print(f"✓ Reward Calculator initialized")
    print(f"  - Baseline metric: {reward_calculator.baseline_metric:.4f}")
    print(f"  - Target bit budget: {args.total_bit_budget}")
    print(f"  - Performance weight (α): {reward_calculator.alpha}")
    print(f"  - Budget weight (β): {reward_calculator.beta}")


    # ========== 강화학습을 통한 비트 할당 최적화 ==========
    print("\n" + "="*60)
    print("REINFORCEMENT LEARNING OPTIMIZATION")
    print("="*60)

    best_bit_allocation, training_history = hierarchical_rl_training(
        high_level_env=high_level_env,
        low_level_envs=low_level_envs,
        high_level_policy=high_level_policy,
        low_level_policy=low_level_policy,
        model=model,
        test_dataset=test_dataset,
        tokenizer=tokenizer,
        device=device,
        reward_calculator=reward_calculator,
        args=args,
        num_episodes=30,
        steps_per_episode=10,
        save_dir='./checkpoints'
    )

    # ========== 최종 평가 및 저장 ==========
    print("\n" + "="*60)
    print("FINAL EVALUATION WITH BEST ALLOCATION")
    print("="*60)

    # 최고 성능 비트 할당으로 양자화
    final_quantized_model = quantize_model_headwise(
        model, best_bit_allocation, device
    )

    # 최종 평가
    if args.eval_type == 'ppl':
        final_metric = perplexity_standard(
            final_quantized_model, test_dataset, tokenizer, device,
            args.max_length, stride=512
        )
        baseline_metric = baseline_perplexity
        metric_name = "Perplexity"
    elif args.eval_type == 'acc':
        final_metric = accuracy_standard(
            final_quantized_model, test_dataset, tokenizer, device
        )
        baseline_metric = baseline_accuracy
        metric_name = "Accuracy"

    del final_quantized_model
    torch.cuda.empty_cache()

    # 최종 통계
    all_bits = [best_bit_allocation[l][h] 
                for l in best_bit_allocation 
                for h in best_bit_allocation[l]]

    final_avg_bits = np.mean(all_bits)
    
    print(f"\nFinal Results:")
    print(f"  Baseline {metric_name}: {baseline_metric:.4f}")
    print(f"  Final {metric_name}: {final_metric:.4f}")
    print(f"  Degradation: {((final_metric - baseline_metric) / baseline_metric * 100):.2f}%")
    print(f"  Average bits: {final_avg_bits:.2f}")
    print(f"  Min bits: {np.min(all_bits)}")
    print(f"  Max bits: {np.max(all_bits)}")

    # ✅ 결과 저장
    # JSON으로 저장
    results_json = {
        'timestamp': timestamp,
        'config': {
            'model': args.model,
            'dataset': args.dataset,
            'eval_type': args.eval_type,
            'total_bit_budget': args.total_bit_budget,
            'min_bits': args.min_bits,
            'max_bits': args.max_bits,
            'seed': args.seed
        },
        'baseline': {
            metric_name.lower(): float(baseline_metric)
        },
        'final': {
            metric_name.lower(): float(final_metric),
            'degradation_percent': float((final_metric - baseline_metric) / baseline_metric * 100),
            'avg_bits': float(final_avg_bits),
            'min_bits': int(np.min(all_bits)),
            'max_bits': int(np.max(all_bits))
        },
        'training': {
            'num_episodes': len(training_history['episodes']),
            'final_reward': float(training_history['rewards'][-1]) if training_history['rewards'] else 0,
            'best_reward': float(max(training_history['rewards'])) if training_history['rewards'] else 0
        }
    }
    
    json_path = os.path.join(results_dir, f'{filename_base}.json')
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"\n✓ Results saved to: {json_path}")
    
    # PyTorch 형식으로 저장
    torch_results = {
        'config': results_json['config'],
        'baseline_metric': baseline_metric,
        'final_metric': final_metric,
        'best_bit_allocation': best_bit_allocation,
        'training_history': training_history,
        'all_bits': all_bits
    }
    
    torch_path = os.path.join(results_dir, f'{filename_base}.pt')
    torch.save(torch_results, torch_path)
    print(f"✓ Detailed results saved to: {torch_path}")
    
    # Bit allocation 텍스트 파일로 저장
    txt_path = os.path.join(results_dir, f'{filename_base}_allocation.txt')
    with open(txt_path, 'w') as f:
        f.write(f"Bit Allocation Results\n")
        f.write(f"=" * 60 + "\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Target Bit Budget: {args.total_bit_budget}\n")
        f.write(f"Actual Average Bits: {final_avg_bits:.2f}\n")
        f.write(f"Baseline {metric_name}: {baseline_metric:.4f}\n")
        f.write(f"Final {metric_name}: {final_metric:.4f}\n")
        f.write(f"Degradation: {((final_metric - baseline_metric) / baseline_metric * 100):.2f}%\n")
        f.write(f"\n" + "=" * 60 + "\n")
        f.write(f"Layer-wise Bit Allocation:\n")
        f.write(f"=" * 60 + "\n\n")
        
        for layer_idx in sorted(best_bit_allocation.keys()):
            bits = [best_bit_allocation[layer_idx][h] for h in range(len(best_bit_allocation[layer_idx]))]
            f.write(f"Layer {layer_idx:2d} (avg: {np.mean(bits):4.1f}): {bits}\n")
        
        f.write(f"\n" + "=" * 60 + "\n")
        f.write(f"Statistics:\n")
        f.write(f"  Min bits: {np.min(all_bits)}\n")
        f.write(f"  Max bits: {np.max(all_bits)}\n")
        f.write(f"  Std bits: {np.std(all_bits):.2f}\n")
        f.write(f"  Total heads: {len(all_bits)}\n")
    
    print(f"✓ Bit allocation saved to: {txt_path}")

    print(f"\n✓ Training completed successfully!")


if __name__ == "__main__":
    main()