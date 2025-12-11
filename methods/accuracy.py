import torch
import torch.nn.functional as F
from tqdm import tqdm

def accuracy_standard(model, dataset, tokenizer, device):
    """
    데이터셋 타입(LAMBADA vs CBT)을 감지하여 적절한 정확도 측정 함수를 호출합니다.
    """
    model.eval()
    
    features = dataset.features.keys()
    
    if 'options' in features and 'answer' in features:
        return evaluate_cbt(model, dataset, tokenizer, device)
    elif 'text' in features:
        return evaluate_lambada(model, dataset, tokenizer, device)
    else:
        raise ValueError(f"지원하지 않는 데이터셋 형식입니다. Features: {features}")


def evaluate_lambada(model, dataset, tokenizer, device):
    total_count = 0
    correct_count = 0
    
    print("Evaluating LAMBADA Accuracy...")
    
    for sample in tqdm(dataset):
        text = sample['text']
        
        if not text or len(text.strip()) == 0:
            continue

        if len(text) > 5000:
            text = text[-5000:]
            
        encodings = tokenizer(text, return_tensors='pt')
        input_ids = encodings.input_ids.to(device)
        
        if input_ids.numel() == 0:
            continue

        if input_ids.size(1) > 1024:
            input_ids = input_ids[:, -1024:]
        
        if input_ids.size(1) == 0:
            continue

        try:
            with torch.no_grad():
                outputs = model(input_ids)
                logits = outputs.logits
                
            if input_ids.size(1) < 2:
                continue

            pred_logits = logits[0, -2, :]
            pred_token_id = torch.argmax(pred_logits).item()
            target_token_id = input_ids[0, -1].item()
            
            if pred_token_id == target_token_id:
                correct_count += 1
            
            total_count += 1
            
        except RuntimeError as e:
            print(f"\nSkipping sample due to error: {e}")
            continue

    if total_count == 0:
        return 0.0

    acc = correct_count / total_count
    return acc


def evaluate_cbt(model, dataset, tokenizer, device):
    total_count = 0
    correct_count = 0
    
    print("Evaluating CBT Accuracy...")
    
    for sample in tqdm(dataset):
        context_sentences = "".join(sample['sentences'])
        question = sample['question']
        
        if 'XXXXX' in question:
            query_part = question.split('XXXXX')[0]
        else:
            query_part = question
            
        full_context = context_sentences + " " + query_part
        
        options = sample['options']
        answer = sample['answer']
        
        context_enc = tokenizer(full_context, return_tensors='pt')
        context_input_ids = context_enc.input_ids.to(device)
        
        if context_input_ids.numel() == 0:
            continue
            
        if context_input_ids.shape[1] > 1024:
            context_input_ids = context_input_ids[:, -1024:]

        with torch.no_grad():
            outputs = model(context_input_ids)
            next_token_logits = outputs.logits[0, -1, :]
            
        best_score = -float('inf')
        best_option = None
        
        for option in options:
            option_id = tokenizer.encode(" " + option, add_special_tokens=False)[0]
            score = next_token_logits[option_id].item()
            
            if score > best_score:
                best_score = score
                best_option = option
        
        if best_option == answer:
            correct_count += 1
            
        total_count += 1

    if total_count == 0:
        return 0.0

    acc = correct_count / total_count
    return acc