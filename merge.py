import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

base_model_path = "./dolphin-32b-model"
adapter_path = "./adapter_ciberseguridad_32b"
merged_model_path = "./merged_model_32b"

print("[*] ===================================================")
print("[*] FUSIÓN DE ADAPTADOR LORA CON MODELO BASE (32B)")
print("[*] ===================================================")

if not os.path.exists(base_model_path):
    raise FileNotFoundError(f"[-] No se encontró el modelo base en '{base_model_path}'.")

if not os.path.exists(adapter_path):
    raise FileNotFoundError(f"[-] No se encontró el adaptador LoRA en '{adapter_path}'.")

print(f"[*] Cargando modelo base desde '{base_model_path}'...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

print(f"[*] Cargando adaptador LoRA desde '{adapter_path}' y aplicando merge...")
model = PeftModel.from_pretrained(base_model, adapter_path)
merged_model = model.merge_and_unload()

print(f"[*] Guardando modelo fusionado completo en '{merged_model_path}'...")
merged_model.save_pretrained(merged_model_path, safe_serialization=True)
tokenizer.save_pretrained(merged_model_path)

print(f"[+] ¡Fusión completada con éxito! Modelo listo en '{merged_model_path}'.")
