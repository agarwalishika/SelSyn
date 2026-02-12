import os
from transformers import TrainingArguments
from trl import SFTTrainer
import pandas as pd
from datasets import Dataset, load_dataset
import pickle
from argparse import ArgumentParser
import torch
import submodlib as sb
import pickle
import numpy as np

def parse_df(dataset_name):
    df = load_dataset(dataset_name)['train'].to_pandas()[:40000]
    dataset = []
    for i, row in df.iterrows():
        dataset.append({
            "source": "LMArena2024",
            "messages": [{
                "content": row['prompt'][0],
                "role": "user"
            },
            {
                "content": row['response_a'][0] if row['winner'] == "model_a" else row['response_b'][0],
                "role": "assistant"
            }],
            "num_turns": 2
        })
    return Dataset.from_list(dataset)

##################################################### TRAINING #####################################################
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer
from datasets import Dataset

def train(df, ft_model_name):
    # Model configuration
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    output_dir = f"/shared/storage-01/users/ishikaa2/sft_amazon/{ft_model_name}"

    # QLoRA configuration - 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # Load model with quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)

    # LoRA configuration - targeting common attention modules
    peft_config = LoraConfig(
        r=16,  # LoRA rank
        lora_alpha=32,  # LoRA alpha
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # Apply LoRA
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Training arguments optimized for A40 (48GB VRAM)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,  # Adjust based on your sequence length
        gradient_accumulation_steps=4,  # Effective batch size = 16
        gradient_checkpointing=True,  # Crucial for memory efficiency
        optim="paged_adamw_8bit",  # Memory-efficient optimizer
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=False,  # Use bf16 instead
        bf16=True,
        max_grad_norm=0.3,
        group_by_length=True,  # Group samples by length for efficiency
        report_to="tensorboard",
        ddp_find_unused_parameters=False,
    )

    # Initialize SFTTrainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=df,
        processing_class=tokenizer,
    )

    # Train
    trainer.train()

    # Save the final model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Training complete! Model saved to {output_dir}")

if __name__ == "__main__":
    argparser = ArgumentParser()
    argparser.add_argument("--split", default="data_env_gym", type=str)
    args = argparser.parse_args()

    conversations_df = parse_df("ishikaa/lmarena_2024")
    half = int(0.5 * len(conversations_df))
    fourth = int(0.25 * len(conversations_df))

    if args.split == "full":
        train(conversations_df, "full") 
        
    if args.split == "random_0.5":
        train(conversations_df.shuffle().select(range(half)), "random_0.5")
    if args.split == "random_0.25":
        train(conversations_df.shuffle().select(range(fourth)), "random_0.25")

    if "less" in args.split:
        less_influence = torch.load("/home/ishikaa2/LESS/selected_data/lma24/lma24_influence_score.pt")
        values, indicies = torch.sort(less_influence, descending=True)

        if "0.5" in args.split:
            train(conversations_df.select(indicies[:half].cpu()), "less_0.5")
        if "0.25" in args.split:
            train(conversations_df.select(indicies[:fourth].cpu()), "less_0.25")

    if "delift" in args.split:
        setting = args.split.split("_")[-1]
        with open(f'/home/ishikaa2/NN-CIFT/utility/{setting}_lmarena_2024_data.pkl', 'rb') as f:
            data_sijs = np.array(pickle.load(f)).squeeze()
        with open(f'/home/ishikaa2/NN-CIFT/utility/{setting}_lmarena_2024|lmarena_2024_pairwise.pkl', 'rb') as f:
            private_sijs = np.array(pickle.load(f)).squeeze()

        data_sijs = (data_sijs - data_sijs.min()) / (data_sijs.max() - data_sijs.min())
        private_sijs = (private_sijs - private_sijs.min()) / (private_sijs.max() - private_sijs.min())
        n, num_privates = private_sijs.shape
        fl = sb.functions.facilityLocationConditionalGain.FacilityLocationConditionalGainFunction(n, num_privates, data_sijs=data_sijs, private_sijs=private_sijs)

        if "0.5" in args.split:
            subset = fl.maximize(budget=half, optimizer='LazyGreedy', stopIfZeroGain=False, stopIfNegativeGain=False, verbose=False)
            subset = np.array(subset)[:, 0].astype(np.int32)
            train(conversations_df.select(subset), f"{args.split}_0.5")

        if "0.25" in args.split:
            subset = fl.maximize(budget=fourth, optimizer='LazyGreedy', stopIfZeroGain=False, stopIfNegativeGain=False, verbose=False)
            subset = np.array(subset)[:, 0].astype(np.int32)
            train(conversations_df.select(subset), f"{args.split}_0.25")
    

    def parse_syn_data(path):
        with open(path, 'rb') as f:
            samples = pickle.load(f)
        temp = pd.DataFrame.from_dict(samples)
        for i, _ in temp.iterrows():
            if isinstance(temp.iloc[i]['messages'][1]['content'], list):
                temp.iloc[i]['messages'][1]['content'] = temp.iloc[i]['messages'][1]['content'][0]
            if isinstance(temp.iloc[i]['messages'][0]['content'], list):
                temp.iloc[i]['messages'][0]['content'] = temp.iloc[i]['messages'][0]['content'][0]
            if not isinstance(temp.iloc[i]['messages'][1]['content'], str):
                temp.iloc[i]['messages'][1]['content'] = str(temp.iloc[i]['messages'][1]['content'])
        conversations_df = Dataset.from_pandas(temp)
        return conversations_df
    
    if args.split == "data_env_gym":
        conversations_df = parse_syn_data("data_env_gym/self_samples.pkl")
        train(conversations_df, "data_env_gym_self")
    
    if args.split == "self_instruct":
        conversations_df = parse_syn_data('self_instruct/self_samples.pkl')
        train(conversations_df, "self_instruct_self")
