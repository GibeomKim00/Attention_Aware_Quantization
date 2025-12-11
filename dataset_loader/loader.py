import logging
from datasets import load_dataset

# num_samples 인자 추가 (기본값 None)
def loading(dataset, data_type, num_samples=None):
    if dataset == "wikitext2":
        print("Loading WikiText-2 test set...")
        test_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=data_type)
    elif dataset == "wikitext103":
        print("Loading WikiText103 test set...")
        test_dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=data_type)
    
    elif dataset == "ptb":
        print("Loading Penn Treebank test set...")
        test_dataset = load_dataset("ptb_text_only", split=data_type, trust_remote_code=True)
    
    elif dataset == "lambada":
        print("Loading LAMBADA test set...")
        test_dataset = load_dataset("lambada", split=data_type)
    
    elif dataset == "cbt_cn":
        print("Loading CBT-CN (Common Nouns) test set...")
        test_dataset = load_dataset("cbt", "CN", split=data_type)
    
    elif dataset == "cbt_ne":
        print("Loading CBT-NE (Named Entities) test set...")
        test_dataset = load_dataset("cbt", "NE", split=data_type)
    
    else:
        logging.error(f"There is no {dataset}")
        return None

    # 데이터셋 슬라이싱 로직 추가
    if num_samples is not None:
        print(f"Limiting dataset to {num_samples} samples...")
        if len(test_dataset) > num_samples:
            # select를 사용하여 앞부분 데이터만 추출
            test_dataset = test_dataset.select(range(num_samples))
        else:
            print(f"Dataset has fewer samples ({len(test_dataset)}) than requested ({num_samples}). Using full dataset.")

    return test_dataset