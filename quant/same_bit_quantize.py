"""
Uniform (Same-bit) Quantization
모든 헤드에 동일한 비트 수를 적용하는 양자화
"""
import copy
import torch
import numpy as np


class UniformQuantizedAttention:
    """
    모든 헤드에 동일한 비트로 activation 양자화
    """
    def __init__(self, attn_module, bits, num_heads, head_dim):
        """
        Args:
            attn_module: GPT2Attention module
            bits: 모든 헤드에 적용할 비트 수
            num_heads: 헤드 개수
            head_dim: 헤드 차원
        """
        self.attn_module = attn_module
        self.bits = bits
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # ✅ 버전 호환성 체크
        if hasattr(attn_module, '_attn'):
            self.use_attn_method = True
            self.original_forward = attn_module._attn
        else:
            self.use_attn_method = False
            self.original_forward = None
        
        # Hook 등록
        self.register_quantization_hook()
    
    def register_quantization_hook(self):
        """Forward pass에 양자화 로직 삽입"""
        
        if self.use_attn_method:
            # ===== 방법 1: _attn 메서드 교체 (구버전) =====
            original_attn = self.original_forward
            bits = self.bits
            
            def quantized_attn(query, key, value, attention_mask=None, head_mask=None):
                """
                Quantized attention computation
                모든 헤드를 동일한 비트로 양자화
                
                Args:
                    query: [batch, num_heads, seq_len, head_dim]
                    key: [batch, num_heads, seq_len, head_dim]
                    value: [batch, num_heads, seq_len, head_dim]
                """
                # ===== Activation 양자화: 모든 헤드 동일 비트 =====
                query = symmetric_quantization(query, bits)
                key = symmetric_quantization(key, bits)
                value = symmetric_quantization(value, bits)
                
                # 원래 attention 연산 수행
                attn_output, attn_weights = original_attn(
                    query, key, value, attention_mask, head_mask
                )
                
                return attn_output, attn_weights
            
            # Forward 교체
            self.attn_module._attn = quantized_attn
            
        else:
            # ===== 방법 2: forward hook 사용 (신버전) =====
            bits = self.bits
            
            def quantization_hook(module, input, output):
                """
                Forward hook for activation quantization
                신버전 transformers에서 사용
                """
                # Output 구조 확인
                if isinstance(output, tuple):
                    attn_output = output[0]
                    rest_outputs = output[1:]
                else:
                    attn_output = output
                    rest_outputs = tuple()
                
                # attn_output shape: [batch, seq_len, hidden_size]
                # 전체를 동일한 비트로 양자화
                quantized_attn_output = symmetric_quantization(attn_output, bits)
                
                # 원래 output 구조 유지
                if rest_outputs:
                    return (quantized_attn_output,) + rest_outputs
                else:
                    return quantized_attn_output
            
            # Hook 등록
            self.attn_module.register_forward_hook(quantization_hook)


def quantize_uniform(model, bits, device='cuda'):
    """
    모든 헤드에 동일한 비트로 Weight와 Activation 양자화
    
    Args:
        model: GPT2LMHeadModel
        bits: 적용할 비트 수 (예: 4, 8)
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
    num_layers = quantized_model.config.n_layer
    head_dim = hidden_size // num_heads
    
    print("\n" + "="*60)
    print(f"APPLYING UNIFORM {bits}-BIT QUANTIZATION")
    print("="*60)
    print(f"Quantizing ALL heads with {bits} bits")
    print(f"Total layers: {num_layers}")
    print(f"Total heads: {num_layers * num_heads}")
    print("Quantizing Weights (W_Q, W_K, W_V) and Activations (Q, K, V)...")
    print()
    
    for layer_idx in range(num_layers):
        transformer_block = quantized_model.transformer.h[layer_idx]
        attn_module = transformer_block.attn
        
        # ========== 1. Weight 양자화 (W_Q, W_K, W_V) ==========
        c_attn_weight = attn_module.c_attn.weight.data
        c_attn_bias = attn_module.c_attn.bias.data
        
        # 모든 헤드를 동일한 비트로 양자화
        for head_idx in range(num_heads):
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
        
        # Output projection 양자화 (동일한 비트)
        c_proj_weight = attn_module.c_proj.weight.data
        c_proj_bias = attn_module.c_proj.bias.data
        attn_module.c_proj.weight.data = symmetric_quantization(c_proj_weight, bits)
        attn_module.c_proj.bias.data = symmetric_quantization(c_proj_bias, bits)
        
        # ========== 2. Activation 양자화 Hook 등록 ==========
        UniformQuantizedAttention(
            attn_module=attn_module,
            bits=bits,
            num_heads=num_heads,
            head_dim=head_dim
        )
        
        # 진행상황 출력
        if (layer_idx + 1) % 6 == 0 or layer_idx == 0:
            print(f"  ✓ Layer {layer_idx}: {bits}-bit applied to all {num_heads} heads")
    
    print()
    print(f"✓ Weight quantization completed!")
    print(f"✓ Activation quantization hooks registered!")
    print(f"✓ All {num_layers * num_heads} heads quantized to {bits} bits")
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
    if bits >= 16:  # 16bit 이상이면 양자화 안함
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