import torch
import numpy as np
from scipy.stats import entropy

def extract_attention_patterns(model, dataset, tokenizer, device, num_samples=100):
    '''
    각 헤드의 attention pattern을 추출하고 중요도를 계산
    '''
    model.to(device)
    model.eval()

    attention_stats = {}
    num_layers = model.config.n_layer
    num_heads = model.config.n_head

    # 각 레이어와 헤드에 대한 통계 초기화
    for layer in range(num_layers):
        attention_stats[layer] = {}
        for head in range(num_heads):
            attention_stats[layer][head] = {
                'entropy': [],
                'mean_attention': [],
                'sparsity': []
            }

    try:
        dataset = dataset.shuffle(seed=42)
    except Exception as e:
        print(f"Warning: Could not shuffle dataset. using default order. ({e})")
    
    actual_samples = min(num_samples, len(dataset))
    print(f"Processing {actual_samples} samples for attention pattern extraction...")
    
    available_columns = dataset.column_names if hasattr(dataset, 'column_names') else dataset.features.keys()
    
    with torch.no_grad():
        for i in range(actual_samples):
            sample = dataset[i]
            text = None

            if 'sentences' in available_columns and 'question' in available_columns:
                context = " ".join(sample['sentences'])
                question = sample['question']
                # 빈칸(XXXXX)이 있으면 그 앞까지만 사용 (Causal LM 특성 반영)
                if 'XXXXX' in question:
                    question = question.split('XXXXX')[0]
                text = context + " " + question

            elif 'text' in available_columns:
                text = sample['text']

            elif 'sentence' in available_columns:
                text = sample['sentence']
            
            else:
                print(f"Skipping sample {i}: No suitable text column found in {available_columns}")
                continue

            # 빈 텍스트는 스킵
            if not text or len(text.strip()) == 0:
                continue

            # 입력 토큰화 (길이 제한 및 패딩)
            inputs = tokenizer(text, return_tensors='pt', 
                               max_length=1024, truncation=True,
                               padding='max_length').to(device)
            
            # attention 가중치 추출
            outputs = model(**inputs, output_attentions=True)
            attentions = outputs.attentions # tuple of (batch, num_heads, seq_len, seq_len)

            # 각 레이어와 헤드별로 통계 계산
            for layer_idx, layer_attention in enumerate(attentions):
                layer_attention = layer_attention[0]    # batch 제거 -> (num_heads, seq_len, seq_len)

                for head_idx in range(num_heads):
                    head_attn = layer_attention[head_idx].cpu().numpy() # (seq_len, seq_len)

                    # 1. Entropy 계산(얼마나 분산되어 있는지)
                    valid_rows = [row for row in head_attn if row.sum() > 0]
                    if len(valid_rows) > 0:
                        attn_entropy = np.mean([entropy(row + 1e-10) for row in valid_rows])
                    else:
                        attn_entropy = 0.0

                    # 2. 평균 attention 강도
                    mean_attn = np.mean(head_attn)

                    # 3. Sparsity(얼마나 희소한지)
                    threshold = 0.01
                    sparsity = np.mean(head_attn < threshold)

                    attention_stats[layer_idx][head_idx]['entropy'].append(attn_entropy)
                    attention_stats[layer_idx][head_idx]['mean_attention'].append(mean_attn)
                    attention_stats[layer_idx][head_idx]['sparsity'].append(sparsity)

            # 진행상황 출력
            if (i + 1) % 20 == 0:
                print(f"    Processed {i+1}/{actual_samples} samples")


    # 평균 계산
    for layer in range(num_layers):
        for head in range(num_heads):
            if not attention_stats[layer][head]['entropy']:
                attention_stats[layer][head]['entropy'] = 0.0
                attention_stats[layer][head]['mean_attention'] = 0.0
                attention_stats[layer][head]['sparsity'] = 0.0
            else:
                attention_stats[layer][head]['entropy'] = np.mean(attention_stats[layer][head]['entropy'])
                attention_stats[layer][head]['mean_attention'] = np.mean(attention_stats[layer][head]['mean_attention'])
                attention_stats[layer][head]['sparsity'] = np.mean(attention_stats[layer][head]['sparsity'])

    return attention_stats