from transformers import AutoTokenizer, AutoModel
import numpy as np
import torch
import evaluate
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel
import gc
import pandas as pd
from glob import glob
from data_utils import parse_lmarena_25

CACHE_FILE = 'final_evaluation.csv'

def evaluate_bge(predictions, references):
    embedding_model = SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')
    batch_size = 8
    N = len(predictions)
    scores = np.empty(N, dtype=np.float32)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)

        pred_batch = predictions[start:end]
        ref_batch  = references[start:end]

        pred_emb = embedding_model.encode(
            pred_batch,
            batch_size=len(pred_batch),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        ref_emb = embedding_model.encode(
            ref_batch,
            batch_size=len(ref_batch),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        scores[start:end] = np.sum(pred_emb * ref_emb, axis=1)

    return scores

rouge_metric = evaluate.load('rouge')
def evaluate_rouge(predictions, references):
    scores = np.array([rouge_metric.compute(predictions=[p], references=[r])['rouge1'] for p, r in zip(predictions, references)])
    
    return scores

def inference(model_path):
    student_model = LLM(model_path, tensor_parallel_size=1, gpu_memory_utilization=0.8, trust_remote_code=True)
    sampling_params = SamplingParams(temperature=0.6, max_tokens=2048)
    prompts = [f"## User: {p}\n## Assistant: " for p in list(dataset['prompt'])]
    outputs = student_model.generate(prompts, sampling_params=sampling_params)
    outputs = [o.outputs[0].text.strip().replace("\n", " ") for o in outputs]

    destroy_model_parallel()
    del student_model, sampling_params
    gc.collect()
    torch.cuda.empty_cache()
    # torch.distributed.destroy_process_group()

    return outputs

if __name__ == "__main__":
    # dataset = parse_lmarena_25('ishikaa/lmarena_2025')[:1000]
    # dataset.to_csv(CACHE_FILE)
    dataset = pd.read_csv(CACHE_FILE)
    
    models = glob("/shared/storage-01/users/ishikaa2/sft_amazon/final_models/*")
    models.append("Qwen/Qwen2.5-7B-Instruct")
    for model in tqdm(models, desc="looping through models"):
        key = f"{model.split('/')[-1]}_rouge"
        if key in list(dataset.columns): continue

        outputs = list(dataset[f"{model.split('/')[-1]}_outputs"])
        rouge = evaluate_rouge(outputs, list(dataset['completion']))
        dataset[key] = rouge
        dataset.to_csv(CACHE_FILE)
