import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
import argparse
from tqdm import tqdm
import copy
import json
import os

# 업로드된 모듈들 import (실제 경로에 맞게 수정 필요)
import sys
sys.path.append('/mnt/user-data/uploads')
from quant.quantize import quantize_model_headwise
from methods.perplexity import perplexity_standard


def measure_head_sensitivity(
    model_name='gpt2',
    dataset_name='wikitext',
    dataset_config='wikitext-2-raw-v1',
    device='cuda',
    bit_levels=[8, 4, 2, 0],
    output_dir='ppl'
):
    """
    각 헤드를 서로 다른 비트로 양자화하고 perplexity를 측정
    
    Args:
        model_name: 모델 이름
        dataset_name: 데이터셋 이름
        dataset_config: 데이터셋 config
        device: 'cuda' or 'cpu'
        bit_levels: 테스트할 비트 레벨 리스트
        output_dir: 결과를 저장할 디렉토리
    
    Returns:
        results: dict with sensitivity analysis results
    """
    print("\n" + "="*70)
    print("HEAD-WISE QUANTIZATION SENSITIVITY ANALYSIS")
    print("="*70)
    
    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n✓ Output directory created: {output_dir}/")
    
    # 모델 및 토크나이저 로드
    print(f"\n1. Loading model: {model_name}")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    num_layers = model.config.n_layer
    num_heads = model.config.n_head
    
    print(f"   - Layers: {num_layers}")
    print(f"   - Heads per layer: {num_heads}")
    print(f"   - Total heads: {num_layers * num_heads}")
    
    # 데이터셋 로드
    print(f"\n2. Loading dataset: {dataset_name} ({dataset_config})")
    dataset = load_dataset(dataset_name, dataset_config, split='test')
    print(f"   - Using {len(dataset)} samples (full test set)")
    
    # Baseline perplexity 측정
    print(f"\n3. Measuring baseline perplexity (FP32)...")
    baseline_ppl = perplexity_standard(
        model, dataset, tokenizer, device,
        max_length=1024, stride=512
    )
    print(f"   ✓ Baseline PPL: {baseline_ppl:.2f}")
    
    # 각 헤드별 sensitivity 분석
    results = {
        'baseline_ppl': baseline_ppl,
        'bit_levels': bit_levels,
        'layer_results': {},
        'head_results': {}
    }
    
    print(f"\n4. Analyzing head sensitivity...")
    print(f"   Testing bit levels: {bit_levels}")
    print("-" * 70)
    
    total_heads = num_layers * num_heads
    progress_bar = tqdm(total=total_heads, desc="Testing heads")
    
    for layer_idx in range(num_layers):
        results['layer_results'][layer_idx] = {}
        
        for head_idx in range(num_heads):
            head_id = f"L{layer_idx}H{head_idx}"
            results['head_results'][head_id] = {}
            
            # 각 헤드별 결과를 저장할 딕셔너리
            head_result = {
                'head_id': head_id,
                'layer': layer_idx,
                'head': head_idx,
                'baseline_ppl': baseline_ppl,
                'results': {}
            }
            
            # 각 비트 레벨에 대해 테스트
            for bits in bit_levels:
                # 이 헤드만 양자화, 나머지는 FP32 (16비트 이상)
                bit_allocation = {}
                for l in range(num_layers):
                    bit_allocation[l] = {}
                    for h in range(num_heads):
                        if l == layer_idx and h == head_idx:
                            bit_allocation[l][h] = bits
                        else:
                            bit_allocation[l][h] = 32  # FP32 유지
                
                # 양자화 수행
                quantized_model = quantize_model_headwise(
                    model, bit_allocation, device
                )
                
                # Perplexity 측정
                ppl = perplexity_standard(
                    quantized_model, dataset, tokenizer, device,
                    max_length=1024, stride=512
                )
                
                # 결과 저장
                ppl_degradation = ((ppl - baseline_ppl) / baseline_ppl) * 100
                results['head_results'][head_id][f'{bits}bit'] = {
                    'ppl': ppl,
                    'degradation_percent': ppl_degradation
                }
                
                # 헤드별 결과에도 저장
                head_result['results'][f'{bits}bit'] = {
                    'ppl': float(ppl),
                    'degradation_percent': float(ppl_degradation)
                }
                
                # 메모리 정리
                del quantized_model
                torch.cuda.empty_cache()
            
            # 헤드별 결과를 JSON 파일로 저장
            output_file = os.path.join(output_dir, f"{head_id}.json")
            with open(output_file, 'w') as f:
                json.dump(head_result, f, indent=2)
            
            progress_bar.update(1)
            
            # 중간 결과 출력 (매 레이어마다)
            if (head_idx + 1) == num_heads:
                print(f"\n   Layer {layer_idx} completed:")
                for bits in bit_levels:
                    avg_deg = np.mean([
                        results['head_results'][f"L{layer_idx}H{h}"][f'{bits}bit']['degradation_percent']
                        for h in range(num_heads)
                    ])
                    print(f"     {bits}bit avg degradation: {avg_deg:+.2f}%")
                print(f"   ✓ Saved {num_heads} files to {output_dir}/")
    
    progress_bar.close()
    
    # 통계 계산
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    
    for bits in bit_levels:
        all_degradations = [
            results['head_results'][head_id][f'{bits}bit']['degradation_percent']
            for head_id in results['head_results']
        ]
        
        print(f"\n{bits}-bit quantization:")
        print(f"  Mean degradation: {np.mean(all_degradations):+.2f}%")
        print(f"  Std degradation:  {np.std(all_degradations):.2f}%")
        print(f"  Min degradation:  {np.min(all_degradations):+.2f}%")
        print(f"  Max degradation:  {np.max(all_degradations):+.2f}%")
        
        # 가장 민감한 헤드 top-5
        sorted_heads = sorted(
            results['head_results'].items(),
            key=lambda x: x[1][f'{bits}bit']['degradation_percent'],
            reverse=True
        )[:5]
        
        print(f"  Most sensitive heads:")
        for head_id, data in sorted_heads:
            deg = data[f'{bits}bit']['degradation_percent']
            ppl = data[f'{bits}bit']['ppl']
            print(f"    {head_id}: {deg:+.2f}% (PPL: {ppl:.2f})")
    
    print(f"\n✓ All results saved to {output_dir}/ directory")
    print(f"  Total files: {num_layers * num_heads}")
    
    return results


def compare_all_heads_same_bits(
    model_name='gpt2',
    dataset_name='wikitext',
    dataset_config='wikitext-2-raw-v1',
    device='cuda',
    bit_levels=[8, 4, 2, 0]
):
    """
    모든 헤드를 동일한 비트로 양자화하고 비교
    
    Args:
        model_name: 모델 이름
        dataset_name: 데이터셋 이름
        dataset_config: 데이터셋 config
        device: 'cuda' or 'cpu'
        bit_levels: 테스트할 비트 레벨 리스트
    
    Returns:
        results: dict with comparison results
    """
    print("\n" + "="*70)
    print("UNIFORM QUANTIZATION COMPARISON")
    print("="*70)
    
    # 모델 및 토크나이저 로드
    print(f"\n1. Loading model: {model_name}")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    num_layers = model.config.n_layer
    num_heads = model.config.n_head
    
    print(f"   - Layers: {num_layers}")
    print(f"   - Heads per layer: {num_heads}")
    
    # 데이터셋 로드
    print(f"\n2. Loading dataset: {dataset_name} ({dataset_config})")
    dataset = load_dataset(dataset_name, dataset_config, split='test')
    print(f"   - Using {len(dataset)} samples (full test set)")
    
    # Baseline perplexity
    print(f"\n3. Measuring baseline perplexity (FP32)...")
    baseline_ppl = perplexity_standard(
        model, dataset, tokenizer, device,
        max_length=1024, stride=512
    )
    print(f"   ✓ Baseline PPL: {baseline_ppl:.2f}")
    
    # 각 비트 레벨에 대해 테스트
    results = {
        'baseline_ppl': baseline_ppl,
        'uniform_quantization': {}
    }
    
    print(f"\n4. Testing uniform quantization...")
    print("-" * 70)
    
    for bits in bit_levels:
        print(f"\nTesting {bits}-bit uniform quantization...")
        
        # 모든 헤드를 동일한 비트로 설정
        bit_allocation = {}
        for layer_idx in range(num_layers):
            bit_allocation[layer_idx] = {}
            for head_idx in range(num_heads):
                bit_allocation[layer_idx][head_idx] = bits
        
        # 양자화 수행
        quantized_model = quantize_model_headwise(
            model, bit_allocation, device
        )
        
        # Perplexity 측정
        ppl = perplexity_standard(
            quantized_model, dataset, tokenizer, device,
            max_length=1024, stride=512
        )
        
        ppl_degradation = ((ppl - baseline_ppl) / baseline_ppl) * 100
        
        results['uniform_quantization'][f'{bits}bit'] = {
            'ppl': ppl,
            'degradation_percent': ppl_degradation
        }
        
        print(f"  ✓ {bits}-bit PPL: {ppl:.2f} ({ppl_degradation:+.2f}%)")
        
        # 메모리 정리
        del quantized_model
        torch.cuda.empty_cache()
    
    # 요약 출력
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\nBaseline (FP32): {baseline_ppl:.2f}")
    print("\nUniform Quantization Results:")
    for bits in bit_levels:
        data = results['uniform_quantization'][f'{bits}bit']
        print(f"  {bits}-bit: PPL={data['ppl']:.2f}, "
              f"Degradation={data['degradation_percent']:+.2f}%")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Head-wise Quantization Sensitivity Analysis')
    parser.add_argument('--model', type=str, default='gpt2-medium',
                        help='Model name (default: gpt2-medium)')
    parser.add_argument('--dataset', type=str, default='wikitext',
                        help='Dataset name (default: wikitext)')
    parser.add_argument('--dataset_config', type=str, default='wikitext-2-raw-v1',
                        help='Dataset config (default: wikitext-2-raw-v1)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (default: cuda)')
    parser.add_argument('--mode', type=str, choices=['individual', 'uniform', 'both'],
                        default='uniform',
                        help='Analysis mode: individual (per-head), uniform (all same), or both')
    parser.add_argument('--bit_levels', type=int, nargs='+', default=[8, 4, 2, 0],
                        help='Bit levels to test (default: 8 4 2 0)')
    parser.add_argument('--output_dir', type=str, default='ppl',
                        help='Directory to save per-head results (default: ppl)')
    parser.add_argument('--save_results', type=str, default=None,
                        help='Path to save results (optional)')
    
    args = parser.parse_args()
    
    # GPU 사용 가능 확인
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    results = {}
    
    # Uniform quantization (모든 헤드 동일)
    if args.mode in ['uniform', 'both']:
        uniform_results = compare_all_heads_same_bits(
            model_name=args.model,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            device=args.device,
            bit_levels=args.bit_levels
        )
        results['uniform'] = uniform_results
    
    # Individual head sensitivity (각 헤드 개별)
    if args.mode in ['individual', 'both']:
        individual_results = measure_head_sensitivity(
            model_name=args.model,
            dataset_name=args.dataset,
            dataset_config=args.dataset_config,
            device=args.device,
            bit_levels=args.bit_levels,
            output_dir=args.output_dir
        )
        results['individual'] = individual_results
    
    # 결과 저장
    if args.save_results:
        torch.save(results, args.save_results)
        print(f"\n✓ Results saved to: {args.save_results}")
    
    return results


if __name__ == '__main__':
    main()