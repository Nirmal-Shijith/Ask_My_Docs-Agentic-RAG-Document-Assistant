import subprocess
from app.config import OLLAMA_MODEL


def generate_answer(prompt: str, model: str = OLLAMA_MODEL) -> str:
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    return result.stdout.strip()
