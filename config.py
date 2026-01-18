from pydantic_settings import BaseSettings, SettingsConfigDict


class LLM(BaseSettings):
    vllm_host: str
    vllm_port: int
    model: str
    temperature: float
    max_tokens: int

    model_config = SettingsConfigDict(
        env_file=".env_llm",
        env_file_encoding="utf-8",
    )


class MlFLow(BaseSettings):
    mlflow_host: str
    mlflow_port: int

    model_config = SettingsConfigDict(
        env_file=".env_mlflow",
        env_file_encoding="utf-8",
    )

print(MlFLow())