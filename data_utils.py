import pandas as pd
from datasets import load_dataset
import numpy as np
import os
import json
import evaluate

def parse_lmarena(train_file):
    df = load_dataset(train_file)['train'].to_pandas()
    prompts = list(df['prompt'].apply(lambda x: json.loads(x)[0]))
    references = list(df.apply(lambda x: json.loads(x['response_a'])[0] if x['winner'] == "model_a" else json.loads(x['response_b'])[0], axis=1))
    data = list(df.apply(lambda x: str(x['conversation_a'][:2]) if x['winner'] == "model_a" else str(x['conversation_b'][:2]), axis=1))
    
    processed_datasets = pd.DataFrame({"prompt": prompts, "completion": references, "data": data})
    return processed_datasets

def parse_lmarena_25(train_file):
    df = load_dataset(train_file)['train'].to_pandas()
    prompts = list(df['prompt'].apply(lambda x: x[0].replace("\n", " ")))
    references = list(df.apply(lambda x: x['response_a'][0].replace("\n", " ") if x['winner'] == "model_a" else x['response_b'][0].replace("\n", " "), axis=1))
    # data = list(df.apply(lambda x: str(x['conversation_a'][:2]) if x['winner'] == "model_a" else str(x['conversation_b'][:2]), axis=1))
    
    processed_datasets = pd.DataFrame({"prompt": prompts, "completion": references})
    return processed_datasets

def evaluate_lmarena(predictions, references):
    rouge_metric = evaluate.load('rouge')

    scores = []
    for p, r in zip(predictions, references):
        if p is None:
            p = " "
        if r is None: 
            r = " "
        scores.append(rouge_metric.compute(predictions=[p], references=[r])['rouge1'])
    del rouge_metric
    return np.array(scores).reshape((-1,))