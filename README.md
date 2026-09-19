<div align="center">

```ascii
 ▄▄▄▄▄▄▄▄▄▄▄  ▄▄▄▄▄▄▄▄▄▄▄  ▄▄▄▄▄▄▄▄▄▄▄  ▄▄▄▄▄▄▄▄▄▄▄  ▄▄▄▄▄▄▄▄▄▄   ▄▄▄▄▄▄▄▄▄▄▄ 
▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░░░░░░░░░░▌ ▐░░░░░░░░░░░▌
▐░█▀▀▀▀▀▀▀▀▀ ▐░█▀▀▀▀▀▀▀▀▀ ▐░█▀▀▀▀▀▀▀█░▌▐░█▀▀▀▀▀▀▀▀▀ ▐░█▀▀▀▀▀▀▀█░▌▐░█▀▀▀▀▀▀▀▀▀ 
▐░▌          ▐░▌          ▐░▌       ▐░▌▐░▌          ▐░▌       ▐░▌▐░▌          
▐░█▄▄▄▄▄▄▄▄▄ ▐░█▄▄▄▄▄▄▄▄▄ ▐░▌       ▐░▌▐░▌          ▐░▌       ▐░▌▐░█▄▄▄▄▄▄▄▄▄ 
▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░▌       ▐░▌▐░▌          ▐░▌       ▐░▌▐░░░░░░░░░░░▌
 ▀▀▀▀▀▀▀▀▀█░▌ ▀▀▀▀▀▀▀▀▀█░▌▐░▌       ▐░▌▐░▌          ▐░▌       ▐░▌ ▀▀▀▀▀▀▀▀▀█░▌
          ▐░▌          ▐░▌▐░▌       ▐░▌▐░▌          ▐░▌       ▐░▌          ▐░▌
 ▄▄▄▄▄▄▄▄▄█░▌ ▄▄▄▄▄▄▄▄▄█░▌▐░█▄▄▄▄▄▄▄█░▌▐░█▄▄▄▄▄▄▄▄▄ ▐░█▄▄▄▄▄▄▄█░▌ ▄▄▄▄▄▄▄▄▄█░▌
▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░░░░░░░░░░░▌▐░░░░░░░░░░▌ ▐░░░░░░░░░░░▌
 ▀▀▀▀▀▀▀▀▀▀▀  ▀▀▀▀▀▀▀▀▀▀▀  ▀▀▀▀▀▀▀▀▀▀▀  ▀▀▀▀▀▀▀▀▀▀▀  ▀▀▀▀▀▀▀▀▀▀   ▀▀▀▀▀▀▀▀▀▀▀ 
```

# ⚡ OFFENSIVE INTELLIGENCE LLM (32B UNCENSORED) ⚡
### *Autonomous Fine-Tuning Pipeline for Red Teaming, Exploit Dev & Threat Intelligence*

[![License: MIT](https://img.shields.io/badge/License-MIT-00ff66.svg?style=for-the-badge&logo=opensourceinitiative&logoColor=black)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-00E5FF.svg?style=for-the-badge&logo=python&logoColor=black)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B%20bfloat16-FF3366.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PEFT LoRA](https://img.shields.io/badge/PEFT-LoRA%20Rank%2016-yellow.svg?style=for-the-badge&logo=huggingface&logoColor=black)](https://github.com/huggingface/peft)
[![TRL SFT](https://img.shields.io/badge/TRL-SFTTrainer-9933FF.svg?style=for-the-badge&logo=transformers&logoColor=white)](https://github.com/huggingface/trl)
[![Ollama](https://img.shields.io/badge/Deployment-Ollama%20%2F%20GGUF-00FFCC.svg?style=for-the-badge&logo=ollama&logoColor=black)](https://ollama.com/)

<p align="center">
  <b>[ MODEL STATUS: UNCENSORED ]</b> • <b>[ SPECIALTY: OFFSEC / RED TEAM / EXPLOITATION ]</b> • <b>[ TARGET ARCH: 32B / 27B ]</b>
</p>

---

</div>

## 🌐 0x01 :: SYSTEM OVERVIEW & ARCHITECTURE

Este repositorio contiene el pipeline industrial completo para el **Fine-Tuning de modelos de lenguaje de gran escala (32B / 27B parámetros) sin censura**, orientado específicamente a operaciones de **Ciberseguridad Ofensiva, Red Teaming, Ingeniería Inversa, Disecado de Malware y Tácticas MITRE ATT&CK**.

El stack está optimizado con **PEFT / LoRA (bfloat16)** para ejecutarse en estaciones de trabajo y servidores con **128 GB de memoria unificada (Apple Silicon Mac Studio / Multi-GPU RTX 4090 / A100)**, permitiendo entrenamiento continuo, fusión de adaptadores (*merge and unload*) y cuantización a formato **GGUF (Q4_K_M)** para consumo local de baja latencia con **Ollama** o **LM Studio**.

```mermaid
flowchart LR
    A["📦 Raw Offensive Datasets\n(ExploitDB, MITRE, AD, OSINT)"] --> B["⚙️ merge_datasets.py\n(Normalización ChatML + Deduplicación)"]
    B --> C["🔥 dataset_ciberseguridad_fusionado.jsonl"]
    C --> D["🧠 train_local.py\n(LoRA r=16, bf16, SFTTrainer)"]
    D --> E["💾 LoRA Adapter Weights\n(adapter_ciberseguridad_32b)"]
    E --> F["⚡ merge.py\n(Base Model + LoRA Merge)"]
    F --> G["🛡️ GGUF Quantization\n(llama.cpp Q4_K_M)"]
    G --> H["🚀 Modelfile -> Ollama Engine"]
```

---

## 📂 0x02 :: REPOSITORY MATRIX

```plaintext
├── 📜 merge_datasets.py     # Pipeline ETL para descargar, normalizar a ChatML y unificar datasets
├── 🚀 train_local.py        # Motor de Fine-Tuning LoRA SFT (bfloat16 + gradient accumulation)
├── 🧬 merge.py              # Fusión de tensores LoRA con el modelo base (Zero-loss merge)
├── 🛡️ Modelfile             # Definición de prompt template y configuración de inferencia Ollama
├── 📦 requirements.txt      # Dependencias oficiales (PyTorch, Transformers, PEFT, TRL)
└── 📄 README.md             # Documentación técnica y guía de ejecución
```

---

## 🎯 0x03 :: DATASET INTELLIGENCE ARSENAL

El pipeline de ingesta (`merge_datasets.py`) descarga y normaliza automáticamente los datasets más avanzados de Hugging Face en un esquema conversacional unificado **ChatML**:

| Corpus Identifier | Especialidad | Vector de Conocimiento |
| :--- | :--- | :--- |
| `darkknight25/Exploit_Database_Dataset` | **Exploitation** | Payloads, CVE PoCs, Buffer Overflows y exploits documentados |
| `tandevllc/offsec_redteam_codes` | **Red Teaming** | Scripts de pentesting, bypass de AV/EDR, shellcode loaders |
| `tomvaillant/osint-tool-database` | **OSINT** | Reconocimiento de superficies de ataque, metadata y tracking |
| `AYI-NEDJIMI/mitre-attack-en` | **TTPs Framework** | Mapeo exhaustivo de tácticas, técnicas y procedimientos |
| `AYI-NEDJIMI/ad-attacks-en` | **Active Directory** | Kerberoasting, DCSync, AS-REP roasting, BloodHound vectors |
| `Vyber07/cyber-security` | **Defensive & Offsec** | Ciberinteligencia, forense digital y hardening de sistemas |

---

## ⚙️ 0x04 :: HARDWARE REQUIREMENTS & CONFIGURATION

| Componente | Especificación Recomendada | Modo Mínimo |
| :--- | :--- | :--- |
| **VRAM / Unified RAM** | 128 GB Unified Memory / 2x RTX 4090 / 1x A100 80GB | 64 GB con QLoRA 4-bit |
| **Precision** | `bfloat16` nativo | `fp16` o `int8` |
| **Context Length** | 2048 - 4096 tokens | 2048 tokens |
| **Batch Size (Effective)** | `1` batch per device × `8` gradient accumulation = `8` | `1` × `4` = `4` |
| **LoRA Specs** | `r = 16`, `lora_alpha = 32`, `dropout = 0.05` | `r = 8`, `lora_alpha = 16` |

---

## 🛠️ 0x05 :: STEP-BY-STEP EXECUTION GUIDE

### [STEP 1] Inicializar Entorno Virtual
```bash
# Crear y activar entorno virtual
python -m venv .venv
source .venv/bin/activate   # En Linux/macOS
# .venv\Scripts\Activate.ps1 # En Windows PowerShell

# Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

### [STEP 2] Descargar Modelo Base Uncensored (32B / 27B)
```bash
huggingface-cli login
huggingface-cli download cognitivecomputations/Dolphin-2.9.2-Qwen2.5-32B --local-dir ./dolphin-32b-model
```

### [STEP 3] Ejecutar ETL y Fusión de Datasets
```bash
python merge_datasets.py
```
> *Salida generada: `dataset_ciberseguridad_fusionado.jsonl` con formato ChatML estructurado.*

### [STEP 4] Lanzar el Entrenamiento LoRA
```bash
python train_local.py
```
> *Salida generada: Adaptador en `./adapter_ciberseguridad_32b`.*

### [STEP 5] Fusión de Pesos y Exportación GGUF
```bash
# 1. Fusionar pesos del adaptador con el modelo base
python merge.py

# 2. Convertir a formato GGUF mediante llama.cpp
python llama.cpp/convert_hf_to_gguf.py ./merged_model_32b --outtype bf16 --outfile ./merged_model_32b_bf16.gguf

# 3. Cuantizar a 4-bits para máxima velocidad
./llama.cpp/llama-quantize ./merged_model_32b_bf16.gguf ./merged_model_32b_q4_k_m.gguf Q4_K_M
```

### [STEP 6] Despliegue Local en Ollama
```bash
# Crear y registrar el modelo en Ollama
ollama create cyber-dolphin-32b -f Modelfile

# Ejecutar el modelo en terminal
ollama run cyber-dolphin-32b
```

---

## 🎛️ 0x06 :: LORA HYPERPARAMETER MATRIX

```python
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

---

## ⚠️ 0x07 :: ETHICAL & RED TEAMING DISCLAIMER

> [!WARNING]
> **LEGAL & ETHICAL NOTICE**: Este repositorio, modelos resultantes y scripts asociados han sido diseñados con propósitos exclusivos de **investigación en ciberseguridad, pruebas de penetración autorizadas (Red Teaming), auditoría de código y defensa proactiva**. El autor no se hace responsable del uso indebido, malicioso o no autorizado que terceros puedan realizar con estas herramientas.

---

<div align="center">
  <sub>Developed with ⚔️ for Red Teams, Security Researchers and Ethical Hackers.</sub>
</div>
