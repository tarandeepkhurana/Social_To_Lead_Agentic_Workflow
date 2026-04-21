from functools import lru_cache
from pathlib import Path
from config.settings import KNOWLEDGE_BASE_FILE

@lru_cache(maxsize=1)
def load_knowledge_base() -> str:
    return Path(KNOWLEDGE_BASE_FILE).read_text(encoding="utf-8")

if __name__ == "__main__":
    print(load_knowledge_base())