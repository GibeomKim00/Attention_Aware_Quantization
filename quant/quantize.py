import copy
import torch

import numpy as np
import torch.nn as nn


class QuantizedGPT2Attention:
    """
    헤드별 activation 양자화를 위한 hook wrapper
    """
    def __init__(self, attn_module, layer_idx, head_bit_allocation, num_heads, head_dim):
        """
        Args:
            attn_module: GPT2Attention module
            layer_idx: 레이어 인덱스
            head_bit_allocation: dict {head_idx: bits}
            num_heads: 헤드 개수
            head_dim: 헤드 차원
        """
        self.attn_module = attn_module
        self.layer_idx = layer_idx
        self.head_bit_allocation = head_bit_allocation
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # ✅ 버전 호환성 체크
        if hasattr(attn_module, '_attn'):
            # 구버전: _attn 메서드 존재
            self.use_attn_method = True
            self.original_forward = attn_module._attn
        else:
            # 신버전: _attn 메서드 없음
            self.use_attn_method = False
            self.original_forward = None
        
        # Hook 등록
        self.register_quantization_hook()
    
    def register_quantization_hook(self):
        """Forward pass에 양자화 로직 삽입"""
        
        if self.use_attn_method:
            # ===== 방법 1: _attn 메서드 교체 (구버전) =====
            original_attn = self.original_forward
            
            def quantized_attn(query, key, value, attention_mask=None, head_mask=None):
                """
                Quantized attention computation
                
                Args:
                    query: [batch, num_heads, seq_len, head_dim]
                    key: [batch, num_heads, seq_len, head_dim]
                    value: [batch, num_heads, seq_len, head_dim]
                """
                batch_size = query.shape[0]
                seq_len = query.shape[2]
                
                # ===== Activation 양자화: 헤드별로 Q, K, V 양자화 =====
                for head_idx in range(self.num_heads):
                    bits = self.head_bit_allocation.get(head_idx, 8)  # 기본값 8bit
                    
                    # Q, K, V의 해당 헤드 부분 양자화
                    query[:, head_idx, :, :] = symmetric_quantization(
                        query[:, head_idx, :, :], bits
                    )
                    key[:, head_idx, :, :] = symmetric_quantization(
                        key[:, head_idx, :, :], bits
                    )
                    value[:, head_idx, :, :] = symmetric_quantization(
                        value[:, head_idx, :, :], bits
                    )
                
                # 원래 attention 연산 수행 (이미 양자화된 Q, K, V 사용)
                attn_output, attn_weights = original_attn(
                    query, key, value, attention_mask, head_mask
                )
                
                return attn_output, attn_weights
            
            # Forward 교체
            self.attn_module._attn = quantized_attn
            
        else:
            # ===== 방법 2: forward hook 사용 (신버전) =====
            def quantization_hook(module, input, output):
                """
                Forward hook for activation quantization
                신버전 transformers에서 사용
                
                output 구조:
                - tuple: (attn_output,) or (attn_output, attn_weights) or (attn_output, present, attn_weights)
                """
                # Output이 tuple인지 확인
                if isinstance(output, tuple):
                    attn_output = output[0]
                    rest_outputs = output[1:]
                else:
                    attn_output = output
                    rest_outputs = tuple()
                
                # attn_output shape: [batch, seq_len, hidden_size]
                batch_size, seq_len, hidden_size = attn_output.shape
                head_dim = hidden_size // self.num_heads
                
                # Reshape to separate heads: [batch, seq_len, num_heads, head_dim]
                attn_output_heads = attn_output.view(batch_size, seq_len, self.num_heads, head_dim)
                
                # 헤드별 양자화
                for head_idx in range(self.num_heads):
                    bits = self.head_bit_allocation.get(head_idx, 8)
                    attn_output_heads[:, :, head_idx, :] = symmetric_quantization(
                        attn_output_heads[:, :, head_idx, :], bits
                    )
                
                # Reshape back: [batch, seq_len, hidden_size]
                quantized_attn_output = attn_output_heads.view(batch_size, seq_len, hidden_size)
                
                # 원래 output 구조 유지
                if rest_outputs:
                    return (quantized_attn_output,) + rest_outputs
                else:
                    return quantized_attn_output
            
            # Hook 등록
            self.attn_module.register_forward_hook(quantization_hook)


def quantize_model_headwise(model, bit_allocation, device='cuda'):
    """
    헤드별 비트 할당에 따라 Weight와 Activation을 모두 양자화
    
    Args:
        model: GPT2LMHeadModel
        bit_allocation: dict {layer_idx: {head_idx: bits}}
        device: 'cuda' or 'cpu'
    
    Returns:
        quantized_model: 양자화된 모델
    """
    # 원본 모델 복사
    quantized_model = copy.deepcopy(model)
    quantized_model.to(device)
    quantized_model.eval()
    
    hidden_size = quantized_model.config.hidden_size
    num_heads = quantized_model.config.n_head
    head_dim = hidden_size // num_heads
    
    print("\n" + "="*60)
    print("APPLYING HEAD-WISE QUANTIZATION")
    print("="*60)
    print("Quantizing Weights (W_Q, W_K, W_V) and Activations (Q, K, V)...")
    print()
    
    for layer_idx, head_bits in bit_allocation.items():
        transformer_block = quantized_model.transformer.h[layer_idx]
        attn_module = transformer_block.attn
        
        # ========== 1. Weight 양자화 (W_Q, W_K, W_V) ==========
        c_attn_weight = attn_module.c_attn.weight.data
        c_attn_bias = attn_module.c_attn.bias.data
        
        for head_idx, bits in head_bits.items():
            head_start = head_idx * head_dim
            head_end = head_start + head_dim
            
            # W_Q 양자화 (앞 1/3)
            wq_col_start = head_start
            wq_col_end = head_end
            c_attn_weight[:, wq_col_start:wq_col_end] = symmetric_quantization(
                c_attn_weight[:, wq_col_start:wq_col_end], bits
            )
            c_attn_bias[wq_col_start:wq_col_end] = symmetric_quantization(
                c_attn_bias[wq_col_start:wq_col_end], bits
            )
            
            # W_K 양자화 (중간 1/3)
            wk_col_start = hidden_size + head_start
            wk_col_end = hidden_size + head_end
            c_attn_weight[:, wk_col_start:wk_col_end] = symmetric_quantization(
                c_attn_weight[:, wk_col_start:wk_col_end], bits
            )
            c_attn_bias[wk_col_start:wk_col_end] = symmetric_quantization(
                c_attn_bias[wk_col_start:wk_col_end], bits
            )
            
            # W_V 양자화 (뒤 1/3)
            wv_col_start = 2 * hidden_size + head_start
            wv_col_end = 2 * hidden_size + head_end
            c_attn_weight[:, wv_col_start:wv_col_end] = symmetric_quantization(
                c_attn_weight[:, wv_col_start:wv_col_end], bits
            )
            c_attn_bias[wv_col_start:wv_col_end] = symmetric_quantization(
                c_attn_bias[wv_col_start:wv_col_end], bits
            )
        
        # Output projection 양자화
        avg_bits = int(np.mean(list(head_bits.values())))
        c_proj_weight = attn_module.c_proj.weight.data
        c_proj_bias = attn_module.c_proj.bias.data
        attn_module.c_proj.weight.data = symmetric_quantization(c_proj_weight, avg_bits)
        attn_module.c_proj.bias.data = symmetric_quantization(c_proj_bias, avg_bits)
        
        # ========== 2. Activation 양자화 Hook 등록 ==========
        QuantizedGPT2Attention(
            attn_module=attn_module,
            layer_idx=layer_idx,
            head_bit_allocation=head_bits,
            num_heads=num_heads,
            head_dim=head_dim
        )
        
        if (layer_idx + 1) % 6 == 0 or layer_idx == 0:
            bits_summary = [head_bits[h] for h in sorted(head_bits.keys())[:4]]
            print(f"  ✓ Layer {layer_idx}: bits={bits_summary}... (avg: {avg_bits:.1f})")
    
    print()
    print("✓ Weight quantization completed!")
    print("✓ Activation quantization hooks registered!")
    print("="*60)
    
    return quantized_model


def symmetric_quantization(weight, bits):
    """
    Symmetric quantization (대칭 양자화)
    Weight와 Activation 모두에 사용
    
    Args:
        weight: torch.Tensor to quantize
        bits: number of bits
    
    Returns:
        quantized_weight: torch.Tensor (same shape as input)
    """

    if bits == 0:
        return torch.zeros_like(weight)
    
    if bits > 16:  # 16bit를 넘어가면 양자화 안함
        return weight
    
    # Quantization range
    n_levels = 2 ** bits
    qmin = -(n_levels // 2)
    qmax = (n_levels // 2) - 1
    
    # Scale factor 계산
    max_val = torch.max(torch.abs(weight))
    scale = max_val / qmax
    
    if scale == 0 or torch.isnan(scale) or torch.isinf(scale):
        return weight
    
    # Quantize
    quantized = torch.round(weight / scale)
    quantized = torch.clamp(quantized, qmin, qmax)
    
    # Dequantize
    dequantized = quantized * scale
    
    return dequantized