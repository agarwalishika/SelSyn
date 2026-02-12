from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

setting = "self_instruct_self"
ckpt = "7566"

ft = f"/shared/storage-01/users/ishikaa2/sft_amazon/{setting}/checkpoint-{ckpt}"
final = f"/shared/storage-01/users/ishikaa2/sft_amazon/final_models/{setting}"

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    torch_dtype="bfloat16",
    device_map="cpu"
)

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(base, ft)
model = model.merge_and_unload()


model.save_pretrained(final)
tokenizer.save_pretrained(final)