import numpy as np


class RewardCalculator:
    """
    Hierarchical RL의 Reward 계산
    - 성능 (perplexity 또는 accuracy)
    - 비트 예산 제약 만족도
    - 두 요소를 균형있게 고려
    """
    def __init__(self, baseline_metric, target_bit_budget, 
                 eval_type='ppl', alpha=0.7, beta=0.3):
        """
        Args:
            baseline_metric: baseline 모델의 성능 (ppl 또는 acc)
            target_bit_budget: 목표 평균 비트 수
            eval_type: 'ppl' 또는 'acc'
            alpha: 성능 보상 가중치
            beta: 예산 제약 보상 가중치
        """
        self.baseline_metric = baseline_metric
        self.target_bit_budget = target_bit_budget
        self.eval_type = eval_type
        self.alpha = alpha
        self.beta = beta
        
    def compute_reward(self, quantized_metric, actual_bit_budget):
        """
        전체 reward 계산
        
        Args:
            quantized_metric: 양자화된 모델의 성능
            actual_bit_budget: 실제 사용된 평균 비트 수
        
        Returns:
            total_reward: float
            reward_info: dict (디버깅용 상세 정보)
        """
        # 1. 성능 보상 계산
        performance_reward = self._compute_performance_reward(quantized_metric)
        
        # 2. 예산 제약 보상 계산
        budget_reward = self._compute_budget_reward(actual_bit_budget)
        
        # 3. 전체 보상 (가중 합)
        total_reward = self.alpha * performance_reward + self.beta * budget_reward
        
        reward_info = {
            'total_reward': total_reward,
            'performance_reward': performance_reward,
            'budget_reward': budget_reward,
            'performance_degradation': self._compute_degradation(quantized_metric),
            'budget_violation': abs(actual_bit_budget - self.target_bit_budget)
        }
        
        return total_reward, reward_info
    
    def _compute_performance_reward(self, quantized_metric):
        """
        성능 보상 계산
        - perplexity: 낮을수록 좋음
        - accuracy: 높을수록 좋음
        """
        if self.eval_type == 'ppl':
            # Perplexity degradation (낮을수록 좋음)
            degradation = (quantized_metric - self.baseline_metric) / self.baseline_metric
            
            # Reward: degradation이 작을수록 높은 보상
            # degradation = 0 → reward = 1
            # degradation = 0.1 (10% 증가) → reward ≈ 0
            # degradation > 0.2 → negative reward
            reward = 1.0 - 5.0 * degradation
            
        elif self.eval_type == 'acc':
            # Accuracy degradation (높을수록 좋음)
            degradation = (self.baseline_metric - quantized_metric) / self.baseline_metric
            
            # Reward: degradation이 작을수록 높은 보상
            reward = 1.0 - 5.0 * degradation
        
        else:
            raise ValueError(f"Unknown eval_type: {self.eval_type}")
        
        return reward
    
    def _compute_budget_reward(self, actual_bit_budget):
        """
        예산 제약 보상 계산
        - 목표 비트 예산에 가까울수록 높은 보상
        """
        violation = abs(actual_bit_budget - self.target_bit_budget)
        
        # Gaussian-like reward: 차이가 0에 가까울수록 1
        # violation = 0 → reward = 1
        # violation = 0.5 → reward ≈ 0.6
        # violation = 1.0 → reward ≈ 0.1
        reward = np.exp(-5.0 * violation**2)
        
        return reward
    
    def _compute_degradation(self, quantized_metric):
        """성능 저하율 계산 (% 단위)"""
        if self.eval_type == 'ppl':
            return ((quantized_metric - self.baseline_metric) / self.baseline_metric) * 100
        elif self.eval_type == 'acc':
            return ((self.baseline_metric - quantized_metric) / self.baseline_metric) * 100



'''
**이 코드의 핵심:**

1. **두 가지 보상 요소**:
   Total Reward = α × Performance Reward + β × Budget Reward
'''