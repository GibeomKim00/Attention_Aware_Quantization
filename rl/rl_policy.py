import torch

import torch.nn as nn
import torch.nn.functional as F


class HighLevelPolicy(nn.Module):
    '''
    High-Level Policy Network (Actor-Critic)
    - Input: 레이어별 state (num_layers, 3)
    - Output: 각 레이어의 평균 비트 예산 (실수)
    '''
    def __init__(self, num_layers, state_dim=3, hidden_dim=128,
                 min_bits=2, max_bits=16):
        super(HighLevelPolicy, self).__init__()

        self.num_layers = num_layers
        self.state_dim = state_dim
        self.min_bits = min_bits
        self.max_bits = max_bits

        # Feature extraction(각 레이어를 독립적으로 처리)
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Global context(전체 레이어의 관계 파악)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        # Actor: 각 레이어의 비트 예산 출력
        self.actor_mean = nn.Linear(hidden_dim, 1) # 평균
        self.actor_std = nn.Linear(hidden_dim, 1) # 표준편차

        # 전체 state의 가치 평가
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim * num_layers, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )


    def forward(self, state):
        '''
        Args:
            state: (batch_size, num_layers, state_dim)

        Returns:
            layer_bit_budgets: (batch_size, num_layers) - 각 레이어의 비트 예산
            log_probs: (batch_size, num_layers) - log probability
            value: (batch_size, 1) - state value
        '''
        batch_size = state.shape[0]

        # Reshape: (batch, num_layers, state_dim) -> (batch * num_layers, state_dim)
        state_reshaped = state.view(-1, self.state_dim)
        features = self.feature_net(state_reshaped)

        # Reshape back: (batch * num_layers, hidden) -> (batch, num_layers, hidden)
        features = features.view(batch_size, self.num_layers, -1)

        # LSTM for sequential dependency
        lstm_out, _ = self.lstm(features) 

        # Actor: predict mean and str for each layer
        mean = self.actor_mean(lstm_out).squeeze(-1)
        std = F.softplus(self.actor_std(lstm_out)).squeeze(-1) + 1e-5

        # Scale mean to [min_bits, max_bits]
        mean = torch.sigmoid(mean) * (self.max_bits - self.min_bits) + self.min_bits

        # Sample from Normal distribution
        dist = torch.distributions.Normal(mean, std)
        layer_bit_budgets = dist.rsample()

        layer_bit_budgets = torch.clamp(layer_bit_budgets, self.min_bits, self.max_bits)

        log_probs = dist.log_prob(layer_bit_budgets)

        global_features = lstm_out.reshape(batch_size, -1)  # 또는 lstm_out.contiguous().view(batch_size, -1)
        value = self.critic(global_features)

        return layer_bit_budgets, log_probs, value    

    def evaluate_actions(self, state, actions):
        """
        주어진 actions의 log_prob과 entropy 계산 (PPO 학습용)
        
        Args:
            state: (batch, num_layers, state_dim)
            actions: (batch, num_layers) - 이전에 선택한 action
        
        Returns:
            log_probs: (batch, num_layers)
            entropy: (batch, num_layers)
            value: (batch, 1)
        """
        batch_size = state.shape[0]
        
        # Forward pass
        state_reshaped = state.view(-1, self.state_dim)
        features = self.feature_net(state_reshaped)
        features = features.view(batch_size, self.num_layers, -1)
        lstm_out, _ = self.lstm(features)
        
        mean = self.actor_mean(lstm_out).squeeze(-1)
        std = F.softplus(self.actor_std(lstm_out)).squeeze(-1) + 1e-5
        mean = torch.sigmoid(mean) * (self.max_bits - self.min_bits) + self.min_bits

        # Distribution
        dist = torch.distributions.Normal(mean, std)
        
        # Evaluate given actions
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        
        # Value
        global_features = lstm_out.reshape(batch_size, -1)
        value = self.critic(global_features)
        
        return log_probs, entropy, value
    

class LowLevelPolicy(nn.Module):
    """
    Low-Level Policy Network (Actor-Critic)
    - Input: 헤드별 state (num_heads, 3)
    - Output: 각 헤드의 비트 수 (정수: 2~8)
    """
    def __init__(self, num_heads, state_dim=3, hidden_dim=128, 
                 min_bits=0, max_bits=16):
        super(LowLevelPolicy, self).__init__()
        
        self.num_heads = num_heads
        self.state_dim = state_dim
        self.min_bits = min_bits
        self.max_bits = max_bits
        self.num_bit_options = max_bits - min_bits + 1  # 예: 7 (2~8)
        
        # Feature extraction (각 헤드를 독립적으로 처리)
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Self-attention (헤드 간 관계 파악)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        
        # Actor: 각 헤드의 비트 선택 확률 분포
        self.actor = nn.Linear(hidden_dim, self.num_bit_options)
        
        # Critic: 전체 state의 가치 평가
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim * num_heads, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state):
        """
        Args:
            state: (batch_size, num_heads, state_dim)
        
        Returns:
            head_bit_assignments: (batch_size, num_heads) - 각 헤드의 비트 수 (정수)
            log_probs: (batch_size, num_heads) - log probability
            value: (batch_size, 1) - state value
        """
        batch_size = state.shape[0]
        
        # Feature extraction for each head
        # Reshape: (batch, num_heads, state_dim) -> (batch * num_heads, state_dim)
        state_reshaped = state.view(-1, self.state_dim)
        features = self.feature_net(state_reshaped)
        
        # Reshape back: (batch * num_heads, hidden) -> (batch, num_heads, hidden)
        features = features.view(batch_size, self.num_heads, -1)
        
        # Self-attention to capture head interactions
        attn_out, _ = self.self_attn(features, features, features)  # (batch, num_heads, hidden)
        
        # Actor: predict probability distribution over bit options
        logits = self.actor(attn_out)  # (batch, num_heads, num_bit_options)
        
        # Sample from Categorical distribution for each head
        probs = F.softmax(logits, dim=-1)  # (batch, num_heads, num_bit_options)
        
        # Reshape for sampling
        probs_reshaped = probs.view(-1, self.num_bit_options)  # (batch * num_heads, num_bit_options)
        dist = torch.distributions.Categorical(probs_reshaped)
        
        # Sample bit indices (0 ~ num_bit_options-1)
        bit_indices = dist.sample()  # (batch * num_heads,)
        
        # Convert to actual bit values (2 ~ 8)
        head_bit_assignments = bit_indices + self.min_bits  # (batch * num_heads,)
        head_bit_assignments = head_bit_assignments.view(batch_size, self.num_heads)  # (batch, num_heads)
        
        # Log probabilities
        log_probs = dist.log_prob(bit_indices)  # (batch * num_heads,)
        log_probs = log_probs.view(batch_size, self.num_heads)  # (batch, num_heads)
        
        # Critic: evaluate state value
        global_features = attn_out.reshape(batch_size, -1)  # (batch, num_heads * hidden)
        value = self.critic(global_features)  # (batch, 1)
        
        return head_bit_assignments, log_probs, value
    
    def evaluate_actions(self, state, actions):
        """
        주어진 actions의 log_prob과 entropy 계산 (PPO 학습용)
        
        Args:
            state: (batch, num_heads, state_dim)
            actions: (batch, num_heads) - 이전에 선택한 비트 수 (정수)
        
        Returns:
            log_probs: (batch, num_heads)
            entropy: (batch, num_heads)
            value: (batch, 1)
        """
        batch_size = state.shape[0]
        
        # Forward pass
        state_reshaped = state.view(-1, self.state_dim)
        features = self.feature_net(state_reshaped)
        features = features.view(batch_size, self.num_heads, -1)
        attn_out, _ = self.self_attn(features, features, features)
        
        logits = self.actor(attn_out)  # (batch, num_heads, num_bit_options)
        probs = F.softmax(logits, dim=-1)
        
        # Convert actions (bit values) to indices
        bit_indices = actions - self.min_bits  # (batch, num_heads)
        
        # Reshape for evaluation
        probs_reshaped = probs.view(-1, self.num_bit_options)  # (batch * num_heads, num_bit_options)
        bit_indices_reshaped = bit_indices.view(-1)  # (batch * num_heads,)
        
        dist = torch.distributions.Categorical(probs_reshaped)
        
        # Evaluate given actions
        log_probs = dist.log_prob(bit_indices_reshaped)  # (batch * num_heads,)
        entropy = dist.entropy()  # (batch * num_heads,)
        
        log_probs = log_probs.view(batch_size, self.num_heads)
        entropy = entropy.view(batch_size, self.num_heads)
        
        # Value
        global_features = attn_out.reshape(batch_size, -1)
        value = self.critic(global_features)
        
        return log_probs, entropy, value