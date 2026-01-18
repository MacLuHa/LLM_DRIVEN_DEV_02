from __future__ import annotations

import enum
import time
import json
import typing
import csv

import httpx
import numpy as np
import mlflow
from openai import OpenAI

from config import LLM, MlFLow


class LLM_CONFIG(enum.StrEnum):
    API_KEY = "Not need"


def vllm_httpx(user_text: str, config: LLM, timeout_s: float = 120.0, retries: int = 1) -> tuple[str, dict]:
    url = f"http://{config.vllm_host}:{config.vllm_port}/v1/chat/completions"

    payload = {
        "model": config.model,
        "messages": [{"role": "user", "content": user_text}],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }

    last_exc = None
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=timeout_s) as client:
                r = client.post(url, json=payload)
                r.raise_for_status()
                data = r.json()

            text = data["choices"][0]["message"]["content"]
            meta = {"usage": data.get("usage"), "id": data.get("id"), "model": data.get("model")}
            return text, meta

        except (httpx.ReadTimeout, httpx.ConnectTimeout) as e:
            last_exc = e
            # небольшой backoff
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise


def openai_request(user_text: str, config: LLM) -> tuple[str, dict]:
    """OpenAI-клиент для vllm."""
    client = OpenAI(
        api_key=LLM_CONFIG.API_KEY,
        base_url=f"http://{config.vllm_host}:{config.vllm_port}/v1/",
    )

    resp = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": user_text}],
        temperature=getattr(config, "temperature", 0.2),
        max_tokens=getattr(config, "max_tokens", 512),
    )

    text = resp.choices[0].message.content

    usage = None
    if getattr(resp, "usage", None) is not None:
        usage = {
            "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
            "completion_tokens": getattr(resp.usage, "completion_tokens", None),
            "total_tokens": getattr(resp.usage, "total_tokens", None),
        }

    meta = {
        "usage": usage,
        "id": getattr(resp, "id", None),
        "model": getattr(resp, "model", None),
    }
    return text, meta


def _percentile(arr: np.ndarray, p: float) -> float:
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, p))


LLMCall = typing.Callable[[str, LLM], tuple[str, dict]]


def run_and_log(method_name: str, fn: LLMCall, prompts: list[str], config: LLM) -> None:
    """Сбор метрик + запись в MLflow."""
    lat_ms: list[float] = []
    rows: list[dict] = []

    # params (один раз на run)
    mlflow.log_param("method", method_name)
    mlflow.log_param("vllm_host", getattr(config, "vllm_host", None))
    mlflow.log_param("vllm_port", getattr(config, "vllm_port", None))
    mlflow.log_param("model", getattr(config, "model", None))
    mlflow.log_param("temperature", getattr(config, "temperature", None))
    mlflow.log_param("max_tokens", getattr(config, "max_tokens", None))

    start_all = time.perf_counter()

    success = 0
    timeouts = 0
    errors = 0

    for step, prompt in enumerate(prompts):
        t0 = time.perf_counter()
        text = None
        meta = {}
        err_type = None
        err_msg = None

        try:
            text, meta = fn(prompt, config)  # может кинуть timeout
            success += 1

        except (httpx.ReadTimeout, httpx.ConnectTimeout) as e:
            timeouts += 1
            errors += 1
            err_type = type(e).__name__
            err_msg = str(e)

        except Exception as e:
            errors += 1
            err_type = type(e).__name__
            err_msg = str(e)

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        # логируем latency всегда, даже при ошибке
        mlflow.log_metric("latency_ms", float(latency_ms), step=step)

        if text is None:
            # метрики ошибок по шагам
            mlflow.log_metric("is_error", 1.0, step=step)
            if err_type in ("ReadTimeout", "ConnectTimeout"):
                mlflow.log_metric("is_timeout", 1.0, step=step)
            print(f"PROMPT - {prompt}")
            print(f"{method_name}: ERROR {err_type}: {err_msg}\n")
        else:
            mlflow.log_metric("is_error", 0.0, step=step)
            mlflow.log_metric("is_timeout", 0.0, step=step)

            usage = (meta or {}).get("usage") or {}
            completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None

            out_chars = len(text)
            dt = max((t1 - t0), 1e-9)
            mlflow.log_metric("output_chars", float(out_chars), step=step)
            mlflow.log_metric("output_chars_per_sec", float(out_chars / dt), step=step)

            if completion_tokens is not None:
                mlflow.log_metric("completion_tokens", float(completion_tokens), step=step)
                mlflow.log_metric("tokens_per_sec", float(completion_tokens / dt), step=step)

            print(f"PROMPT - {prompt}")
            print(f"{method_name}:\n\t{text}\n")
            print(f"latency_ms={latency_ms:.1f}, output_chars={out_chars}\n")

        rows.append(
            {
                "step": step,
                "prompt": prompt,
                "response": text,
                "latency_ms": latency_ms,
                "usage": (meta or {}).get("usage"),
                "error_type": err_type,
                "error_msg": err_msg,
            }
        )

        print(f"PROMPT - {prompt}")
        print(f"{method_name}:\n\t{text}\n")
        print(f"latency_ms={latency_ms:.1f}, output_chars={out_chars}\n")

    total_time = max(time.perf_counter() - start_all, 1e-9)
    lat_arr = np.array(lat_ms, dtype=float)

    mlflow.log_metric("latency_ms_mean", float(np.mean(lat_arr)))
    mlflow.log_metric("latency_ms_p50", _percentile(lat_arr, 50))
    mlflow.log_metric("latency_ms_p95", _percentile(lat_arr, 95))
    mlflow.log_metric("latency_ms_p99", _percentile(lat_arr, 99))
    mlflow.log_metric("requests_per_sec", float(len(prompts) / total_time))

    # артефакты будут храниться в mflow
    results_json_path = f"results_{method_name}.json"

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    try:
        mlflow.log_artifact(results_json_path)
    except:
        pass


def main():
    import os
    
    mlflow_cfg = MlFLow()
    tracking_uri = f"http://{mlflow_cfg.mlflow_host}:{mlflow_cfg.mlflow_port}"

    mlflow.set_tracking_uri(tracking_uri)
    
    os.environ["MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD"] = "True"
    os.environ["MLFLOW_MULTIPART_UPLOAD_CHUNK_SIZE"] = "209715200"
    os.environ["MLFLOW_MULTIPART_UPLOAD_MAX_WORKERS"] = "1"
    os.environ["MLFLOW_ARTIFACT_UPLOAD_MAX_WORKERS"] = "1"
    os.environ["AZURE_STORAGE_MAX_CONCURRENCY"] = "1"
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "3600"

    llm = LLM()
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    mlflow.set_experiment("local-llm-vllm-benchmark")

    with mlflow.start_run(run_name="vllm_httpx"):
        run_and_log("vllm_httpx", vllm_httpx, prompts, llm)

    with mlflow.start_run(run_name="openai_client"):
        run_and_log("openai_client", openai_request, prompts, llm)


if __name__ == "__main__":
    main()
