import sys
import os

sys.path.append(os.path.abspath("..")) 

from vllm import LLM, SamplingParams
from data_utils import *
import pandas as pd
import json
import pickle
import torch

def format_conversation(row):
    return f"## User: {row['prompt']}\n## Assistant: {row['output']}"


def evaluation():
    student_model = LLM('Qwen/Qwen2.5-7B-Instruct', tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=0.8, trust_remote_code=True)
    sampling_params = SamplingParams(temperature=0.6, max_tokens=2048)
    prompts = [f"## User: {p}\n## Assistant: " for p in list(dataset['prompt'])]
    outputs = student_model.generate(prompts, sampling_params=sampling_params)
    outputs = [o.outputs[0].text.strip().replace("\n", " ") for o in outputs]

    pd.DataFrame.from_dict({
        "prompt": prompts,
        "output": outputs
    }).to_csv(CACHE_FILE)

    del student_model, sampling_params

def data_gen_policy(threshold=0.5):
    df = pd.read_csv(CACHE_FILE)
    
    if "similarity_score" not in list(df.columns):
        similarity_score = evaluate_lmarena(list(df['output']), list(dataset['completion']))
        df['similarity_score'] = similarity_score
        df.to_csv(CACHE_FILE)

    threshold = float(df['similarity_score'].mean())
    return df[df['similarity_score'] <= threshold]


def data_gen_engine(mistakes: pd.DataFrame, teacher_name='Qwen/Qwen2.5-7B-Instruct', num_samples=40000):
    teacher_model = LLM(teacher_name, tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=0.8, trust_remote_code=True)
    sampling_params = SamplingParams(temperature=0.6, max_tokens=300)

    prompt = lambda row: f"""You are a experienced machine learning engineer and your role is create training data for a model. We will focus on improving skills related to the following mistake made by a student:
{format_conversation(row)}

You have two tasks. First, identify the particular skill that the student is weak in. Second, generate a training sample that targets the skill for the student to learn. Fill out the below JSON for outputs:

{{
    "weak_skill": <output the particular skill that the student is weak in, given the conversation>,
    "training_sample_question": <output the question of the generated target sample that will help the student improve>,
    "training_sample_answer": <output the answer to the corresponding question outputted in "training_sample_question">
}}"""

    generated_dataset = []
    inputs = [prompt(row) for _, row in mistakes.iterrows()]

    while len(generated_dataset) < num_samples:
        outputs = teacher_model.generate(inputs, sampling_params=sampling_params)
        outputs = [o.outputs[0].text.strip() for o in outputs]

        with open('cache2.pkl', 'wb+') as f: pickle.dump(outputs, f)

        for i, output in enumerate(outputs):
            if not ("{" in output and "}" in output[output.index("{"):]): continue
            try:
                output = output[output.index("{"):]
                output = output[:output.index("}")+1]
                parsed_data = json.loads(output)

                generated_dataset.append({
                    "source": "DataGymEnv",
                    "messages": [
                        {"role": "user", "content": parsed_data['training_sample_question']},
                        {"role": "assistant", "content": parsed_data['training_sample_answer']},
                        
                    ],
                    "num_turns": 2
                })

                if i % 100 == 0:
                    with open(GEN_SAMPLES_FILE, 'wb+') as f: pickle.dump(generated_dataset, f)
            except:
                continue
            
        with open(GEN_SAMPLES_FILE, 'wb+') as f: pickle.dump(generated_dataset, f)
        

if __name__ == "__main__":
    dataset = parse_lmarena("ishikaa/lmarena_2024")[:40000]
    CACHE_FILE = 'cache.csv'

    # evaluation()
    mistakes = data_gen_policy()
    print('\n\n\nNumber of mistakes made: ', len(mistakes), '\n\n\n')

    GEN_SAMPLES_FILE = 'self_samples.pkl'
    data_gen_engine(mistakes)

    GEN_SAMPLES_FILE = 'teacher_samples.pkl'
    data_gen_engine(mistakes, teacher_name="Qwen/Qwen2.5-32B-Instruct")