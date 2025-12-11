import torch
import logging
import math

import torch.nn as nn

from datasets import load_dataset
from tqdm import tqdm

def perplexity_standard(model, test_dataset, tokenizer, device, max_length=1024, stride=512):
    '''
    Sliding window로 전체 텍스트에 대해 perplexity 계산
    '''

    # 데이터셋의 텍스트 필드 자동 감지
    if len(test_dataset) > 0:
        first_item = test_dataset[0]
        if 'text' in first_item:
            text_field = 'text'
        elif 'sentence' in first_item:
            text_field = 'sentence'
        else:
            raise KeyError(f"Unknown text field. Available fields: {list(first_item.keys())}")
    else:
        raise ValueError("Test dataset is empty")

    print(f"Using field: '{text_field}'")
    
    '''
    데이터셋을 불러오면 보통 다음과 같이 저장되어 있음
    test_dataset = [
        {"text": "The Eiffel Tower is in Paris."},
        {"text": ""},
        {"text": "It was built in 1889."},
        {"text": "It is one of the most famous landmarks in the world."},
        {"text": ""}
    ]
    
    item[text_field].strip(): 공백/빈 문자열 제거 후 비어 있을 경우 제외
    리스트 안에 있는 문장끼리 \n\n을 통해 이어붙임
    '''
    text = "\n\n".join([item[text_field] for item in test_dataset if item[text_field].strip()])

    print('Tokenizing...')
    # return_tensors: pytorch tensor로 반환하라는 의미
    encoding = tokenizer(text, return_tensors='pt')
    input_ids = encoding.input_ids.to(device)

    seq_len = input_ids.size(1)
    print(f"Total tokens: {seq_len:,}")

    # 슬라이딩 윈도우 평가 방식
    max_length = min(max_length, model.config.n_positions)  # 모델이 처리할 수 있는 최대 토큰 길이를 설정
    nlls = []   # 각 슬라이딩 윈도우에서 계산한 negative log-likelihood 값을 저장하는 리스트
    prev_end_loc = 0    # 이전 윈도우가 끝난 위치를 저장하는 변수

    model.to(device)
    model.eval()
    print(f"Evaluating with max_length={max_length}, stride={stride}...")

    with torch.no_grad():
        '''
        - range(0, seq_len, stride): begin_loc은 0, stride, 2*stride 값을 가짐
        - tqdm: for문의 진행 상황을 시각적으로 표시해주는 라이브러리
        '''
        for begin_loc in tqdm(range(0, seq_len, stride), desc="Calculating perplexity"):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc

            input_chunk = input_ids[:, begin_loc:end_loc]
            target_ids = input_chunk.clone()
            target_ids[:, :-trg_len] = -100 # 이미 평가했던 토큰들은 loss 계산에서 제외, -100을 줄 경우 모델이 손실을 평가할 때 무시한다.

            '''
            input_chunk = [1,2,3,4]라고 하면 model은 1을 보고 2를 예측, 1과 2를 보고 3을 예측한다.
            이를 labels인 target_ids와 비교하여 손실을 자동으로 계산한다.
            이때 손실은 자동으로 cross-entropy loss를 사용
            '''
            outputs = model(input_chunk, labels=target_ids)

            # outputs.loss가 평균 손실을 계산한 값이기에 trg_len을 곱해 negative log-likelihood를 구한다.
            neg_log_likelihood = outputs.loss * trg_len
            nlls.append(neg_log_likelihood)

            prev_end_loc = end_loc
            if end_loc == seq_len:
                break

    # PPL 계산
    ppl = torch.exp(torch.stack(nlls).sum() / seq_len)
    return ppl.item()


def perplexity_custom(model, dataset, tokenizer, test_data, device):
    '''
    문장이 총 5개라면 standard는 5개의 문장을 하나의 문장으로 합쳐서 평가를 진행한다면
    custom은 5개의 문장을 개별적으로 loss를 계산한다.
    '''
    model.eval()
    total_loss = 0.0
    total_token = 0

    print(f"Evaluating on {len(test_data)} sequences...")

    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    with torch.no_grad():
        for tokens in tqdm(test_data, desc="Evaluating"):
            if len(tokens) < 2:
                continue

            input_ids = tokens[:-1].unsqueeze(0).to(device)
            target_ids = tokens[1:].to(device)

            try:
                outputs = model(input_ids)
                logits = outputs.logits[0]

                loss = loss_fn(logits, target_ids)

                total_loss += loss.item()
                total_token += target_ids.size(0)

            except RuntimeError as e:
                if "out of memory" in str(e):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                else:
                    continue

    if total_token == 0:
        return float('inf')
    
    avg_loss = total_loss / total_token
    ppl = math.exp(avg_loss)

    return ppl