import numpy as np


class HighLevelEnvironment:
    '''
    High-Level Controller Environment
    - 각 레이어에 비트 예산을 할당
    - State: 레이어별 헤드 중요도 통계
    - Action: 각 레이어의 평균 비트 수
    '''
    def __init__(self, model, importance_scores, total_bit_budget,
                 min_bits=2, max_bits=16):
        '''
        Args:
            importance_scores: compute_head_importance()의 출력값
            total_bit_budget: 전체 평균 비트 예산(ex. 4.0)
        '''
        self.model = model
        self.importance_scores = importance_scores
        self.total_bit_budget = total_bit_budget
        self.min_bits = min_bits
        self.max_bits = max_bits

        self.num_layers = model.config.n_layer
        self.num_heads = model.config.n_head
        self.total_heads = self.num_layers * self.num_heads

        # 레이어별 평균 즁요도 계산
        self.layer_importance = self._compute_layer_importance()

    
    def _compute_layer_importance(self):
        '''
        각 레이어의 평균 중요도 계산
        '''
        layer_importance = {}
        for layer_idx in range(self.num_layers):
            scores = [self.importance_scores[layer_idx][head_idx] 
                      for head_idx in range(self.num_heads)]
            layer_importance[layer_idx] = np.mean(scores)

        return layer_importance


    def get_state(self):
        '''
        State 반환: 각 레이어의 통계
        Returns:
            state: np.array of shape (num_layers, 3)
                    [layer_importance, normalized_layer_idx, num_heads_in_layer]
        '''

        state = []
        for layer_idx in range(self.num_layers):
            state.append([
                self.layer_importance[layer_idx],
                layer_idx / self.num_layers,
                self.num_heads / self.total_heads
            ])

        return np.array(state, dtype=np.float32)
    
    
    def check_action_validity(self, layer_bit_budgets):
        '''
        Action의 유효성 검사
        Returns:
            is_valid: bool
            adjusted_budgets: 조정된 비트 예산
        '''

        layer_bit_budgets = np.array(layer_bit_budgets)

        # 1. Min/Max 제약
        layer_bit_budgets = np.clip(layer_bit_budgets, self.min_bits, self.max_bits)

        # 2. 전체 평균이 total_bit_budget을 만족하도록 조정
        current_avg = np.mean(layer_bit_budgets)

        if abs(current_avg - self.total_bit_budget) > 0.1: # 허용 오차
            scale_factor = self.total_bit_budget / current_avg
            layer_bit_budgets = layer_bit_budgets * scale_factor
            layer_bit_budgets = np.clip(layer_bit_budgets, self.min_bits, self.max_bits)

            # 재조정 후에도 평균 맞추기
            diff = self.total_bit_budget - np.mean(layer_bit_budgets)
            layer_bit_budgets = layer_bit_budgets + (diff / self.num_layers)
            layer_bit_budgets = np.clip(layer_bit_budgets, self.min_bits, self.max_bits)

        final_avg = np.mean(layer_bit_budgets)
        is_valid = abs(final_avg - self.total_bit_budget) < 0.1

        return is_valid, layer_bit_budgets.tolist()
    


class LowLevelEnvironment:
    '''
    Low-Level controller Environment
    - 주어진 레이어의 비트 예산을 개별 헤드에 할당
    - State: 해당 레이어 내 각 헤드의 중요도
    - Action: 각 헤드의 비트 수(이산값: 2, 4, 8, 16)
    '''
    def __init__(self, layer_idx, importance_scores, layer_bit_budget,
                 num_heads, min_bits=0, max_bits=16):
        '''
        Args:
            - layer_idx: 현재 레이어 인덱스
            - importance_scores : 해당 레이어의 헤드별 중요도 점수
            - layer_bit_budget: High-Level에서 할당받은 이 레이어의 평균 비트
        '''
        self.layer_idx = layer_idx
        self.importance_scores = importance_scores # dict {head_idx: importance}
        self.layer_bit_budget = layer_bit_budget
        self.num_heads = num_heads
        self.min_bits = min_bits
        self.max_bits = max_bits

        # 가능한 비트수 
        self.available_bits = list(range(min_bits, max_bits + 1))


    def get_state(self):
        '''
        State 반환: 해당 레이어 내 각 헤드의 특징
        '''
        # 이 레이어 내에서의 상대적 중요도 계산
        importance_values = [self.importance_scores[h] for h in range(self.num_heads)]
        min_imp = min(importance_values)
        max_imp = max(importance_values)

        state = []
        for head_idx in range(self.num_heads):
            importance = self.importance_scores[head_idx]

            # 상대적 중요도(해당 레이어 내에서)
            if max_imp - min_imp > 1e-10:
                relative_importance = (importance - min_imp) / (max_imp - min_imp)
            else:
                relative_importance = 0.5

            state.append([
                importance,
                head_idx / self.num_heads,
                relative_importance
            ])

        return np.array(state, dtype=np.float32)
    

    def check_action_validity(self, head_bit_assignments):
        head_bit_assignments = np.array(head_bit_assignments, dtype=int)

        # 1. Min/Max 제약
        head_bit_assignments = np.array(head_bit_assignments, dtype=int)

        # 2. 평균이 layer_bit_budget을 만족하도록 조정
        current_avg = np.mean(head_bit_assignments)
        target_avg = self.layer_bit_budget

        if abs(current_avg - target_avg) > 0.15:
            # 중요도 기반으로 비트 재분배
            importance_values = np.array([self.importance_scores[h]
                                          for h in range(self.num_heads)])
            
            # 중요도에 비례하여 비트 할당
            total_bits = target_avg * self.num_heads

            # 중요도 정규화
            importance_sum = np.sum(importance_values)
            if importance_sum > 0:
                normalized_importance = importance_values / importance_sum
            else:
                normalized_importance = np.ones(self.num_heads) / self.num_heads

            # 비트 할당
            ideal_bits = total_bits * normalized_importance
            ideal_bits = np.clip(ideal_bits, self.min_bits, self.max_bits)

            # 정수로 반올림
            head_bit_assignments = np.round(ideal_bits).astype(int)

            # 반올림 후 합이 맞지 않으면 조정
            current_total = np.sum(head_bit_assignments)
            target_total = int(round(total_bits))
            diff = target_total - current_total

            if diff != 0:
                # 중요도가 높은 헤드부터 조정
                sorted_indices = np.argsort(importance_values)[::-1] # 내림차순

                for idx in sorted_indices:
                    if diff == 0:
                        break
                    if diff > 0 and head_bit_assignments[idx] < self.max_bits:
                        head_bit_assignments[idx] += 1
                        diff -= 1
                    elif diff < 0 and head_bit_assignments[idx] > self.min_bits:
                        head_bit_assignments[idx] -= 1
                        diff += 1
        
        final_avg = np.mean(head_bit_assignments)
        is_valid = abs(final_avg - target_avg) < 0.15

        return is_valid, head_bit_assignments.tolist() 