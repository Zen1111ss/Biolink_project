from langchain_ollama import ChatOllama
import yaml
from pathlib import Path

def get_medical_llm(model_name="medical-assistant"):
    """Connects to your local Ollama model."""
    return ChatOllama(
        model=model_name,
        temperature=0.1,
    )

def load_prompt_config(config_path="prompts/medical_agent.yaml"):
    """
    Loads YAML prompt config robustly (relative to project root or this file).
    """
    # Resolve relative to this file's location (src/llm_config.py)
    here = Path(__file__).resolve().parent
    candidate_paths = [
        (here / ".." / config_path).resolve(),   # project_root/prompts/...
        (here / config_path).resolve(),          # src/prompts/... (if you put it there)
        Path(config_path).resolve(),             # absolute or CWD-relative fallback
    ]

    yaml_path = next((p for p in candidate_paths if p.exists()), None)
    if yaml_path is None:
        raise FileNotFoundError(
            f"Prompt YAML not found. Tried: {[str(p) for p in candidate_paths]}"
        )

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Validate required keys
    if "system_template" not in cfg:
        raise ValueError(f"'system_template' missing in {yaml_path}")
    if "agent_name" not in cfg:
        cfg["agent_name"] = "Clinical Research Assistant"

    return cfg
