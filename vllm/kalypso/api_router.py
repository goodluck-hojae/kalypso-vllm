import os

from fastapi import FastAPI
from starlette.datastructures import State

from kalypso import check_engine_api, query_processor
from kalypso.routes import router
from vllm.engine.protocol import EngineClient
from vllm.kalypso.engine import VLLMEngine
from vllm.logger import init_logger

logger = init_logger(__name__)

ENGINE_API = 2


def attach_router(app: FastAPI):
    app.include_router(router)


async def init_kalypso_state(engine_client: EngineClient, state: State) -> None:
    check_engine_api(ENGINE_API)
    logger.info(
        "Starting Semantic Query processor"
    )
    model_name = state.openai_serving_models.base_model_paths[0].name
    per_gpu_budget = await engine_client.engine_core.call_utility_async(
        "get_kv_cache_budget"
    )
    # Each GPU holds the KV cache of its layers (pipeline) and heads (tensor), so the total
    # budget is the per-GPU budget times the number of GPUs (tensor x pipeline parallel size).
    pc = engine_client.vllm_config.parallel_config
    tp_size = pc.tensor_parallel_size * pc.pipeline_parallel_size
    budget = per_gpu_budget * tp_size
    # 11-20: KALYPSO_BUDGET_TOKENS caps qLLM's admission budget below the engine pool,
    # as on the SGLang co-location runs. Unset = whole pool.
    _bt = os.environ.get("KALYPSO_BUDGET_TOKENS")
    _cc = engine_client.vllm_config.cache_config
    _pool = (_cc.num_gpu_blocks or 0) * _cc.block_size
    if _bt and _pool:
        logger.info("Kalypso budget override: %s tokens (engine pool %d tokens)", _bt, _pool)
        budget = min(budget, int(budget / _pool * int(_bt)))
    gib = 1024**3
    logger.info(
        "Semantic Query processor KV budget: per_gpu=%.2f GiB tp_size=%s total=%.2f GiB",
        per_gpu_budget / gib,
        tp_size,
        budget / gib,
    )

    # Hybrid (attention + Mamba) models: vLLM allocates whole pages of cache_config.block_size
    # tokens from one pool, and a tuple costs far more than its prompt pages. Measured on
    # Qwen3.8-27B (/v1/semantic/pinned/engine): a pinned one-page prompt holds 4 pages (attention
    # page + copied partial page, Mamba state slot + its copy) and its running downstream request
    # needs about the same again, so a tuple is charged 4 pages per prompt page plus 5 fixed pages
    # (slack for the suffix/output pages). Attention-only models keep per-token charging. The
    # engine's actual pool (num_gpu_blocks x block_size tokens) caps the budget.
    cache_config = engine_client.vllm_config.cache_config
    is_hybrid = bool(getattr(engine_client.vllm_config.model_config, "is_hybrid", False))
    page_tokens = cache_config.block_size if is_hybrid else 1
    page_multiplier = 4 if is_hybrid else 1
    state_pages = 5 if is_hybrid else 0
    pool_tokens = (cache_config.num_gpu_blocks or 0) * cache_config.block_size or None
    logger.info(
        "Semantic Query processor page charging: page_tokens=%s page_multiplier=%s state_pages=%s pool_tokens=%s",
        page_tokens, page_multiplier, state_pages, pool_tokens,
    )

    # Query processor currently doesn't reflect other requests' budget usage
    state.query_processor = query_processor.QueryProcessor(
        model_name=model_name, budget=budget, engine=VLLMEngine(engine_client, model_name),
        virtual_pinning=os.environ.get("KALYPSO_VIRTUAL_PINNING", "0") == "1",
        blocking=os.environ.get("KALYPSO_BLOCKING", "0") == "1",
        page_tokens=page_tokens, state_pages=state_pages,
        pool_tokens=pool_tokens, page_multiplier=page_multiplier,
    )
    state.query_processor.start_stuck_monitor()
