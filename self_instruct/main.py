
import sys
import os
sys.path.append(os.path.abspath("..")) 

from vllm import LLM, SamplingParams
from data_utils import *
import pandas as pd
import json
import pickle

def format_conversation(row):
    return f"## User: {row['prompt']}\n## Assistant: {row['completion']}"

def data_gen_engine(teacher_name='Qwen/Qwen2.5-7B-Instruct', num_samples=40000):
    teacher_model = LLM(teacher_name, tensor_parallel_size=2, gpu_memory_utilization=0.8, trust_remote_code=True)
    sampling_params = SamplingParams(temperature=0.6, max_tokens=2048)

    prompt = lambda row: f"""You are a experienced machine learning engineer and your role is create training data for a model. Below is a conversation:
{format_conversation(row)}

You have two tasks. First, identify the particular skill that this conversation requires. Second, generate a training sample that targets that skill. Fill out the below JSON for outputs:

{{
    "skill": <output the particular skill that the conversation requires, given the conversation>,
    "training_sample_question": <output the question of the generated target sample that targets the skill>,
    "training_sample_answer": <output the answer to the corresponding question outputted in "training_sample_question">
}}"""

    generated_dataset = []
    inputs = [prompt(row) for _, row in dataset.iterrows()]

    while len(generated_dataset) < num_samples:
        outputs = teacher_model.generate(inputs, sampling_params=sampling_params)
        outputs = [o.outputs[0].text.strip().replace("\n", " ") for o in outputs]

        for output in outputs:
            if not ("{" in output and "}" in output[output.index("{"):]): continue
            try:
                output = output[output.index("{"):]
                output = output[:output.index("}")+1]
                parsed_data = json.loads(output)
                
                generated_dataset.append({
                    "source": "SYN-Baseline",
                    "messages": [
                        {"role": "user", "content": parsed_data['training_sample_question']},
                        {"role": "assistant", "content": parsed_data['training_sample_answer']},
                        
                    ],
                    "num_turns": 2
                })
            except:
                continue

        
        with open(GEN_SAMPLES_FILE, 'wb+') as f: pickle.dump(generated_dataset, f)

if __name__ == "__main__":
    dataset = parse_lmarena("ishikaa/lmarena_2024")[:1000]
    CACHE_FILE = 'cache.csv'

    GEN_SAMPLES_FILE = 'self_samples.pkl'
    data_gen_engine()

    GEN_SAMPLES_FILE = 'teacher_samples.pkl'
    data_gen_engine(teacher_name="Qwen/Qwen2.5-32B-Instruct")