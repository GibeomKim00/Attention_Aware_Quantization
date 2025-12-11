import torch
import os
import datetime

import torch.nn as nn
import numpy as np

from rl.rl_ppo import PPOTrainer, ExperienceBuffer
from quant.quantize import quantize_model_headwise
from methods.perplexity import perplexity_standard
from methods.accuracy import accuracy_standard



def hierarchical_rl_training(
    high_level_env, low_level_envs, 
    high_level_policy, low_level_policy,
    model, test_dataset, tokenizer, device,
    reward_calculator, args,
    num_episodes=100,
    steps_per_episode=50,
    save_dir='./checkpoints'
):
    """
    Hierarchical RL로 최적의 비트 할당 찾기
    
    Args:
        high_level_env: HighLevelEnvironment
        low_level_envs: dict of LowLevelEnvironment
        high_level_policy: HighLevelPolicy
        low_level_policy: LowLevelPolicy
        model: GPT2 모델
        test_dataset: 평가 데이터셋
        tokenizer: tokenizer
        device: 'cuda' or 'cpu'
        reward_calculator: RewardCalculator
        args: 명령행 인자
        num_episodes: 학습 에피소드 수
        steps_per_episode: 에피소드당 step 수
        save_dir: 체크포인트 저장 경로
    
    Returns:
        best_bit_allocation: 최고 성능의 비트 할당
        training_history: 학습 과정 기록
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # 실험 이름: dataset_bits_timestamp
    experiment_name = f"{args.dataset}_{args.total_bit_budget}bit_{timestamp}"
    experiment_dir = os.path.join(save_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # PPO Trainers
    high_level_trainer = PPOTrainer(high_level_policy, lr=3e-4)
    low_level_trainer = PPOTrainer(low_level_policy, lr=3e-4)
    
    # Experience Buffers
    high_level_buffer = ExperienceBuffer()
    low_level_buffer = ExperienceBuffer()
    
    # Tracking
    best_reward = -float('inf')
    best_bit_allocation = None
    training_history = {
        'episodes': [],
        'rewards': [],
        'perplexities': [],
        'avg_bits': [],
        'high_level_loss': [],
        'low_level_loss': []
    }
    
    print("\n" + "="*60)
    print("STARTING HIERARCHICAL RL TRAINING")
    print("="*60)
    print(f"Experiment: {experiment_name}")    
    print(f"Save directory: {experiment_dir}")
    print(f"Episodes: {num_episodes}")
    print(f"Steps per episode: {steps_per_episode}")
    print("")
    
    for episode in range(num_episodes):
        episode_rewards = []
        episode_perplexities = []
        episode_avg_bits = []
        
        print(f"\n[Episode {episode+1}/{num_episodes}]")
        
        for step in range(steps_per_episode):
            # ========== High-Level: 레이어별 비트 예산 결정 ==========
            high_state = high_level_env.get_state()
            high_state_tensor = torch.FloatTensor(high_state).unsqueeze(0).to(device)  # (1, num_layers, 3)
            
            with torch.no_grad():
                layer_bit_budgets, high_log_probs, high_value = high_level_policy(high_state_tensor)
            
            layer_bit_budgets = layer_bit_budgets.squeeze(0).cpu().numpy()  # (num_layers,)
            high_log_probs = high_log_probs.squeeze(0).cpu().numpy()
            high_value = high_value.item()
            
            # 제약 조건 체크 및 조정
            is_valid, layer_bit_budgets = high_level_env.check_action_validity(layer_bit_budgets)
            
            # ========== Low-Level: 각 레이어의 헤드별 비트 할당 ==========
            complete_bit_allocation = {}  # {layer_idx: {head_idx: bits}}
            
            for layer_idx in range(high_level_env.num_layers):
                # 이 레이어의 예산 업데이트
                low_level_envs[layer_idx].layer_bit_budget = layer_bit_budgets[layer_idx]
                
                # Low-Level state
                low_state = low_level_envs[layer_idx].get_state()
                low_state_tensor = torch.FloatTensor(low_state).unsqueeze(0).to(device)  # (1, num_heads, 3)
                
                with torch.no_grad():
                    head_bits, low_log_probs, low_value = low_level_policy(low_state_tensor)
                
                head_bits = head_bits.squeeze(0).cpu().numpy().astype(int)  # (num_heads,)
                low_log_probs = low_log_probs.squeeze(0).cpu().numpy()
                low_value = low_value.item()
                
                # 제약 조건 체크 및 조정
                is_valid, head_bits = low_level_envs[layer_idx].check_action_validity(head_bits)
                
                # 저장
                complete_bit_allocation[layer_idx] = {
                    head_idx: int(head_bits[head_idx]) 
                    for head_idx in range(len(head_bits))
                }
                
                # Low-Level 경험 저장
                low_level_buffer.store(
                    state=low_state,
                    action=head_bits,
                    log_prob=low_log_probs,
                    reward=0,  # 나중에 업데이트
                    value=low_value,
                    done=False
                )
            
            # ========== 모델 양자화 및 평가 ==========
            # 실제 평균 비트 계산
            all_bits = []
            for layer_idx in complete_bit_allocation:
                for head_idx in complete_bit_allocation[layer_idx]:
                    all_bits.append(complete_bit_allocation[layer_idx][head_idx])
            actual_avg_bits = np.mean(all_bits)
            
            # 실제 양자화 수행
            quantized_model = quantize_model_headwise(
                model, complete_bit_allocation, device
            )
            
            # 양자화된 모델 평가
            if args.eval_type == 'ppl':
                quantized_ppl = perplexity_standard(
                    quantized_model, test_dataset, tokenizer, device,
                    args.max_length, stride=512
                )
                quantized_metric = quantized_ppl
            elif args.eval_type == 'acc':
                quantized_acc = accuracy_standard(
                    quantized_model, test_dataset, tokenizer, device
                )
                quantized_metric = quantized_acc

            del quantized_model
            torch.cuda.empty_cache()

            # ========== Reward 계산 ==========
            total_reward, reward_info = reward_calculator.compute_reward(
                quantized_metric=quantized_metric,
                actual_bit_budget=actual_avg_bits
            )
            
            # ========== 경험 저장 (High-Level) ==========
            high_level_buffer.store(
                state=high_state,
                action=layer_bit_budgets,
                log_prob=high_log_probs,
                reward=total_reward,
                value=high_value,
                done=(step == steps_per_episode - 1)
            )
            
            # Low-Level buffer의 reward 업데이트
            # 모든 low-level actions가 같은 reward 받음
            for i in range(len(low_level_buffer.rewards)):
                if low_level_buffer.rewards[i] == 0:  # 이번 step의 경험들
                    low_level_buffer.rewards[i] = total_reward
            
            # Tracking
            episode_rewards.append(total_reward)
            episode_perplexities.append(quantized_metric)
            episode_avg_bits.append(actual_avg_bits)
            
            # 최고 성능 업데이트
            if total_reward > best_reward:
                best_reward = total_reward
                best_bit_allocation = complete_bit_allocation
            
            # Progress
            if (step + 1) % 5 == 0 or step == 0:
                print(f"  Step {step+1}/{steps_per_episode} | "
                      f"Reward: {total_reward:.3f} | "
                      f"PPL: {quantized_metric:.2f} | "
                      f"Bits: {actual_avg_bits:.2f}")
        
        # ========== PPO Update (에피소드 끝) ==========
        if len(high_level_buffer) > 0:
            high_loss_info = high_level_trainer.update(high_level_buffer, num_epochs=4, batch_size=32)
            high_level_buffer.clear()
        else:
            high_loss_info = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0}
        
        if len(low_level_buffer) > 0:
            low_loss_info = low_level_trainer.update(low_level_buffer, num_epochs=4, batch_size=64)
            low_level_buffer.clear()
        else:
            low_loss_info = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0}
        
        # ========== Episode Summary ==========
        avg_reward = np.mean(episode_rewards)
        avg_ppl = np.mean(episode_perplexities)
        avg_bits = np.mean(episode_avg_bits)
        
        training_history['episodes'].append(episode + 1)
        training_history['rewards'].append(avg_reward)
        training_history['perplexities'].append(avg_ppl)
        training_history['avg_bits'].append(avg_bits)
        training_history['high_level_loss'].append(high_loss_info['policy_loss'])
        training_history['low_level_loss'].append(low_loss_info['policy_loss'])
        
        print(f"\n  Episode Summary:")
        print(f"    Avg Reward: {avg_reward:.3f}")
        print(f"    Avg PPL: {avg_ppl:.2f}")
        print(f"    Avg Bits: {avg_bits:.2f}")
        print(f"    High-Level Loss: {high_loss_info['policy_loss']:.4f}")
        print(f"    Low-Level Loss: {low_loss_info['policy_loss']:.4f}")
        print(f"    Best Reward So Far: {best_reward:.3f}")
        
        # ========== 체크포인트 저장 ==========
        if (episode + 1) % 10 == 0:
            checkpoint = {
                'episode': episode + 1,
                'high_level_policy': high_level_policy.state_dict(),
                'low_level_policy': low_level_policy.state_dict(),
                'best_reward': best_reward,
                'best_bit_allocation': best_bit_allocation,
                'training_history': training_history,
                'args': {  
                    'dataset': args.dataset,
                    'total_bit_budget': args.total_bit_budget,
                    'eval_type': args.eval_type
                }
            }
            checkpoint_path = os.path.join(experiment_dir, f'checkpoint_ep{episode+1}.pt')
            torch.save(checkpoint, checkpoint_path)
            print(f"  ✓ Checkpoint saved: checkpoint_ep{episode+1}.pt")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"Best Reward: {best_reward:.3f}")
    print(f"Best Bit Allocation saved.")

    final_results = {
        'best_reward': best_reward,
        'best_bit_allocation': best_bit_allocation,
        'training_history': training_history,
        'final_episode': num_episodes,
        'experiment_name': experiment_name,
        'args': {
            'model': args.model,
            'dataset': args.dataset,
            'eval_type': args.eval_type,
            'total_bit_budget': args.total_bit_budget,
            'min_bits': args.min_bits,
            'max_bits': args.max_bits,
            'seed': args.seed
        }
    }
    final_path = os.path.join(experiment_dir, 'final_results.pt')
    torch.save(final_results, final_path)
    print(f"\n✓ Final results saved to: {final_path}")

    # Policy도 별도 저장
    policy_path = os.path.join(experiment_dir, 'final_policies.pt')
    torch.save({
        'high_level_policy': high_level_policy.state_dict(),
        'low_level_policy': low_level_policy.state_dict(),
    }, policy_path)
    print(f"✓ Final policies saved to: {policy_path}")
    
    return best_bit_allocation, training_history


'''
**이 코드의 핵심 흐름:**

1. **Episode Loop**:
   - 여러 에피소드 반복
   - 각 에피소드는 여러 step

2. **각 Step에서**:
```
   High-Level → 레이어별 예산 결정
        ↓
   Low-Level → 헤드별 비트 할당 (모든 레이어)
        ↓
   양자화 및 평가
        ↓
   Reward 계산
        ↓
   경험 저장
'''