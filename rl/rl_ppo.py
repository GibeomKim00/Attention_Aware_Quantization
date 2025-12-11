import torch

import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ExperienceBuffer:
    """
    PPO 학습을 위한 경험 저장소
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        
    def store(self, state, action, log_prob, reward, value, done):
        """경험 저장"""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
    
    def clear(self):
        """버퍼 초기화"""
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
    
    def get(self):
        """저장된 경험 반환"""
        return (
            self.states,
            self.actions,
            self.log_probs,
            self.rewards,
            self.values,
            self.dones
        )
    
    def __len__(self):
        return len(self.rewards)
    


class PPOTrainer:
    """
    PPO 알고리즘으로 Policy 학습
    """
    def __init__(self, policy, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_epsilon=0.2, entropy_coef=0.01, value_coef=0.5,
                 max_grad_norm=0.5):
        """
        Args:
            policy: High-Level 또는 Low-Level Policy
            lr: learning rate
            gamma: discount factor
            gae_lambda: GAE (Generalized Advantage Estimation) lambda
            clip_epsilon: PPO clipping parameter
            entropy_coef: entropy bonus 가중치
            value_coef: value loss 가중치
            max_grad_norm: gradient clipping
        """
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        
    def compute_gae(self, rewards, values, dones):
        """
        Generalized Advantage Estimation 계산
        
        Args:
            rewards: list of rewards
            values: list of values
            dones: list of done flags
        
        Returns:
            advantages: numpy array
            returns: numpy array
        """
        advantages = []
        gae = 0
        
        # Reverse order로 계산
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0  # terminal state
            else:
                next_value = values[t + 1]
            
            # TD error
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            
            # GAE
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        returns = advantages + np.array(values)
        
        return advantages, returns
    
    def update(self, buffer, num_epochs=4, batch_size=64):
        """
        PPO update
        
        Args:
            buffer: ExperienceBuffer
            num_epochs: update epochs per collection
            batch_size: mini-batch size
        
        Returns:
            loss_info: dict with loss details
        """
        states, actions, old_log_probs, rewards, values, dones = buffer.get()
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(next(self.policy.parameters()).device)
        actions = torch.FloatTensor(np.array(actions)).to(next(self.policy.parameters()).device)
        old_log_probs = torch.FloatTensor(np.array(old_log_probs)).to(next(self.policy.parameters()).device)
        
        # Compute advantages
        advantages, returns = self.compute_gae(rewards, values, dones)
        advantages = torch.FloatTensor(advantages).to(next(self.policy.parameters()).device)
        returns = torch.FloatTensor(returns).to(next(self.policy.parameters()).device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(num_epochs):
            # Mini-batch update
            indices = np.random.permutation(len(states))
            
            for start in range(0, len(states), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate actions
                if len(batch_states.shape) == 3:  # (batch, seq, features)
                    new_log_probs, entropy, new_values = self.policy.evaluate_actions(
                        batch_states, batch_actions
                    )
                    # Sum over sequence dimension
                    new_log_probs = new_log_probs.sum(dim=1)
                    batch_old_log_probs = batch_old_log_probs.sum(dim=1)
                    entropy = entropy.mean(dim=1)
                    batch_advantages = batch_advantages.mean(dim=1) if len(batch_advantages.shape) > 1 else batch_advantages
                else:
                    new_log_probs, entropy, new_values = self.policy.evaluate_actions(
                        batch_states, batch_actions
                    )
                
                # Ratio for PPO
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # Clipped surrogate objective
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(new_values.squeeze(), batch_returns.mean(dim=1) if len(batch_returns.shape) > 1 else batch_returns)
                
                # Entropy bonus (exploration)
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                num_updates += 1
        
        loss_info = {
            'policy_loss': total_policy_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates
        }
        
        return loss_info