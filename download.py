from datasets import load_dataset
import os
dataset = load_dataset(
    "liuhaotian/LLaVA-Pretrain", 
    data_files="blip_laion_cc_sbu_558k.json", 
    split="train"
)