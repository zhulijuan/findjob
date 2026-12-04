import os
from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    model: str
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(gt=0)
    timeout: float = Field(gt=0)
    usage_log: Optional[str] = None


class TaskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = ""
    system_prompt: str = ""
    user_prompt: str
    model: Optional[str] = None
    thinking: bool = False
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, gt=0)


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    model: str
    api_key_env: str
    batch_size: int = Field(default=16, gt=0)
    timeout: float = Field(gt=0)
    usage_log: Optional[str] = None


class VectorStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["faiss"]
    index_path: str


class RagConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corpus_dir: str
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    top_k: int = Field(gt=0)


class RerankConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    base_url: str
    api_key_env: str
    model: str
    top_m: int = Field(default=10, gt=0)


class RewriteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_prompt: str = ""
    max_iterations: int = Field(default=6, gt=0)


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    bm25_candidates: int = Field(default=10, gt=0)
    vector_candidates: int = Field(default=10, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank: RerankConfig
    rewrite: RewriteConfig
    jieba_userdict: Optional[str] = None


class AppConfig(BaseModel):
    llm: LLMConfig
    tasks: dict[str, TaskConfig]
    embedding: Optional[EmbeddingConfig] = None
    vectorstore: Optional[VectorStoreConfig] = None
    rag: Optional[RagConfig] = None
    retrieval: Optional[RetrievalConfig] = None
    agent: Optional[AgentConfig] = None

    def list_tasks(self) -> str:
        lines = []
        for name, task in self.tasks.items():
            desc = f" — {task.description}" if task.description else ""
            lines.append(f"{name}{desc}")
        return "\n".join(lines)


def load_config(path: Union[str, Path] = "config/config.yaml") -> AppConfig:
    load_dotenv()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    # 环境变量优先于 YAML，便于不改配置文件临时切换
    llm = data.setdefault("llm", {})
    if os.environ.get("DEEPSEEK_BASE_URL"):
        llm["base_url"] = os.environ["DEEPSEEK_BASE_URL"]
    if os.environ.get("DEEPSEEK_MODEL"):
        llm["model"] = os.environ["DEEPSEEK_MODEL"]

    return AppConfig.model_validate(data)
