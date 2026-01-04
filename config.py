import os

# --- 路径配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")
DEFAULT_PAPER_DIR = os.path.join(BASE_DIR, "library", "papers")
DEFAULT_IMAGE_DIR = os.path.join(BASE_DIR, "library", "images")

# --- 大模型 API 配置 (以 SiliconFlow 为例，兼容 OpenAI 格式) ---
API_KEY = os.getenv("LLM_API_KEY", "sk-xxx") 
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1") 
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct" 