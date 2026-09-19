import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer
import os

model_path = "./dolphin-32b-model"
dataset_file = "dataset_ciberseguridad_fusionado.jsonl"
output_adapter_dir = "./adapter_ciberseguridad_32b"

print("[*] ===================================================")
print("[*] INICIANDO PIPELINE DE ENTRENAMIENTO OFFENSIVE-LLM ")
print("[*] ===================================================")

if not os.path.exists(dataset_file):
    raise FileNotFoundError(f"[-] No se encontró el dataset '{dataset_file}'. Ejecuta primero 'python merge_datasets.py'")

print(f"[*] Cargando tokenizador desde '{model_path}'...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print(f"[*] Cargando modelo base en bfloat16 desde '{model_path}'...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

print(f"[*] Cargando dataset de entrenamiento: {dataset_file}...")
dataset = load_dataset("json", data_files=dataset_file, split="train")
print(f"[+] Total de muestras para entrenamiento: {len(dataset):,}")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

training_args = TrainingArguments(
    output_dir="./resultado_finetuning_32b",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="epoch",
    fp16=False,
    bfloat16=True,
    optim="adamw_torch",
    num_train_epochs=1,
    save_total_limit=2,
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    peft_config=peft_config,
    max_seq_length=2048,
    tokenizer=tokenizer,
    args=training_args,
)

print("[*] Ejecutando Fine-Tuning LoRA...")
trainer.train()

print(f"[*] Guardando adaptador LoRA en '{output_adapter_dir}'...")
trainer.model.save_pretrained(output_adapter_dir)
tokenizer.save_pretrained(output_adapter_dir)
print(f"[+] ¡Entrenamiento completado exitosamente! Adaptador guardado en '{output_adapter_dir}'.")
