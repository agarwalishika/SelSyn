py sft.py --split "full"
py sft.py --split "random_0.25"
py sft.py --split "random_0.5"
py sft.py --split "less_0.5"
py sft.py --split "less_0.25"
py sft.py --split "0.5_delift_se"
py sft.py --split "0.25_delift_se"
py sft.py --split "self_instruct"
py sft.py --split "data_env_gym"

py evaluate_outputs.py
py evaluate_bge.py
py evaluate_rouge.py