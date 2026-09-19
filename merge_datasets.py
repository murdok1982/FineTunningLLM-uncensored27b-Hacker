from datasets import load_dataset, concatenate_datasets
import os

# Lista de datasets de ciberseguridad, red teaming, exploits y OSINT
dataset_identifiers = [
    "darkknight25/Exploit_Database_Dataset",
    "tandevllc/offsec_redteam_codes",
    "tomvaillant/osint-tool-database",
    "AYI-NEDJIMI/mitre-attack-en",
    "AYI-NEDJIMI/ad-attacks-en",
    "Vyber07/cyber-security"
]

def format_record(example):
    """
    Normaliza cualquier esquema de datos de entrada a un formato estándar de ChatML ('text')
    compatible con SFTTrainer y modelos de la familia Qwen2.5 / Dolphin / Llama.
    """
    # 1. Si ya contiene el campo 'text'
    if "text" in example and example["text"] and isinstance(example["text"], str):
        return {"text": example["text"]}
    
    # 2. Formatos tipo Instruction / Response
    instr = example.get("instruction") or example.get("prompt") or example.get("question") or example.get("input") or ""
    resp = example.get("output") or example.get("response") or example.get("answer") or example.get("completion") or ""
    
    if instr and resp:
        text = f"<|im_start|>user\n{instr}<|im_end|>\n<|im_start|>assistant\n{resp}<|im_end|>"
        return {"text": text}
    
    # 3. Formato Exploit Database (código / descripción)
    if "code" in example or "file" in example:
        desc = example.get("description") or example.get("title") or "Exploit implementation"
        code = example.get("code") or example.get("file") or ""
        platform = example.get("platform", "generic")
        text = f"<|im_start|>user\nProvide technical exploit analysis and source code for: {desc} (Platform: {platform})<|im_end|>\n<|im_start|>assistant\n```\n{code}\n```<|im_end|>"
        return {"text": text}
    
    # 4. Formato estructurado MITRE ATT&CK / AD Attacks / OSINT Tools
    fields = []
    for k, v in example.items():
        if v and isinstance(v, (str, int, float, list, dict)):
            fields.append(f"### {k.replace('_', ' ').capitalize()}:\n{v}")
    
    joined = "\n\n".join(fields)
    text = f"<|im_start|>user\nProvide detailed cybersecurity reference intelligence for the following topic:<|im_end|>\n<|im_start|>assistant\n{joined}<|im_end|>"
    return {"text": text}

loaded_datasets = []

print("[*] Iniciando descarga y normalización de datasets ofensivos...")

for repo in dataset_identifiers:
    try:
        print(f"[>] Descargando: {repo}...")
        ds = load_dataset(repo, split="train")
        # Normalizar todas las columnas a la única columna 'text'
        ds_normalized = ds.map(format_record, remove_columns=ds.column_names)
        loaded_datasets.append(ds_normalized)
        print(f"[+] OK: {repo} -> {len(ds_normalized)} registros procesados.")
    except Exception as e:
        print(f"[-] Error cargando {repo}: {e}")

if loaded_datasets:
    print("\n[*] Concatenando y barajando datasets...")
    combined_dataset = concatenate_datasets(loaded_datasets)
    combined_dataset = combined_dataset.shuffle(seed=42)
    
    output_file = "dataset_ciberseguridad_fusionado.jsonl"
    combined_dataset.to_json(output_file)
    print(f"[+] ¡Éxito! Dataset unificado guardado en '{output_file}' con {len(combined_dataset):,} muestras.")
else:
    print("[-] Error: No se pudo descargar ningún dataset.")
