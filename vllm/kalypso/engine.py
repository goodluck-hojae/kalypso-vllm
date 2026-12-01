import json
import os

from prometheus_client import REGISTRY

from kalypso.budget import KVMemoryManager
from kalypso.engine import CompletionResult, Engine
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest

MAX_TOKENS = 16384

_KV_METRICS = {
    "prefix_queries": "vllm:prefix_cache_queries_total",
    "prefix_hits": "vllm:prefix_cache_hits_total",
    "evicted_blocks": "vllm:kv_block_lifetime_seconds_count",
}
_WORK_METRICS = {
    "prompt_tokens": "vllm:request_prompt_tokens_sum",
    "prefill_tokens_computed": "vllm:request_prefill_kv_computed_tokens_sum",
    "decode_tokens": "vllm:generation_tokens_total",
    "prefill_time_seconds": "vllm:request_prefill_time_seconds_sum",
    "decode_time_seconds": "vllm:request_decode_time_seconds_sum",
    "inference_time_seconds": "vllm:request_inference_time_seconds_sum",
    "preemptions": "vllm:num_preemptions_total",
}


class ClientDisconnectedError(RuntimeError):
    pass


class VLLMEngine(Engine):
    name = "vllm"

    # KALYPSO_CHECKPOINT=on sends the pin request as a raw completion of the chat template
    # (no generation prompt) with vllm_xargs checkpoint=true; needs --mamba-prompt-checkpoint.
    CHECKPOINT = os.environ.get("KALYPSO_CHECKPOINT", "off").lower() == "on"
    PIN_RAW = CHECKPOINT or os.environ.get("KALYPSO_PIN_RAW", "0") == "1"
    CHAT_TEMPLATE_KWARGS = json.loads(os.environ.get("KALYPSO_CHAT_TEMPLATE_KWARGS", "null"))

    def __init__(self, engine_client, model: str):
        self.engine_client = engine_client
        self.model = model

    async def generate(self, raw_request, prompt, max_tokens, pin=False, priority=0):
        if pin and self.PIN_RAW and isinstance(prompt, list):
            return await self._complete(raw_request, self._render_pin_prompt(prompt), max_tokens,
                                        pin, priority, checkpoint=self.CHECKPOINT)
        if isinstance(prompt, str):
            return await self._complete(raw_request, prompt, max_tokens, pin, priority)
        return await self._chat(raw_request, prompt, max_tokens, pin, priority)

    async def unpin(self, request_ids):
        await self.engine_client.engine_core.call_utility_async("unpin_requests", list(request_ids))

    async def pinned_requests(self):
        return await self.engine_client.engine_core.call_utility_async("get_pinned_requests")

    async def scheduler_state(self):
        return await self.engine_client.engine_core.call_utility_async("get_scheduler_state")

    @property
    def errored(self):
        return self.engine_client.errored

    def kv_stats(self):
        wanted = {**_KV_METRICS, **_WORK_METRICS}
        totals = {name: 0.0 for name in wanted.values()}
        found = set()
        for metric in REGISTRY.collect():
            for sample in metric.samples:
                if sample.name in totals:
                    found.add(sample.name)
                    totals[sample.name] += float(sample.value)
        stats = {key: totals[name] for key, name in wanted.items()}
        stats["eviction_metric_available"] = float(_KV_METRICS["evicted_blocks"] in found)
        stats["llm_work_metrics_available"] = float(all(n in found for n in _WORK_METRICS.values()))
        return stats

    def _sampling(self, max_tokens, pin, priority, checkpoint):
        return dict(
            model=self.model,
            max_tokens=min(max_tokens, MAX_TOKENS),
            temperature=0.0,
            seed=42,
            top_p=1.0,
            frequency_penalty=0.5,
            repetition_penalty=float(os.environ.get("KALYPSO_REPPEN", "1.3")),
            priority=priority,
            vllm_xargs={"pinned": pin, "checkpoint": checkpoint},
        )

    def _render_pin_prompt(self, messages) -> str:
        return KVMemoryManager.get_instance().tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, **(self.CHAT_TEMPLATE_KWARGS or {})
        )

    async def _chat(self, raw_request, messages, max_tokens, pin, priority):
        from vllm.entrypoints.openai.chat_completion.api_router import create_chat_completion

        req = ChatCompletionRequest(
            messages=messages,
            chat_template_kwargs=self.CHAT_TEMPLATE_KWARGS,
            **self._sampling(max_tokens, pin, priority, checkpoint=False),
        )
        data = self._decode(await create_chat_completion(request=req, raw_request=raw_request))
        choice = data["choices"][0]
        return CompletionResult(
            text=choice["message"]["content"],
            request_id=data["id"],
            finish_reason=choice.get("finish_reason", ""),
            usage=data.get("usage") or {},
        )

    async def _complete(self, raw_request, prompt, max_tokens, pin, priority, checkpoint=False):
        from vllm.entrypoints.openai.completion.api_router import create_completion

        req = CompletionRequest(
            prompt=prompt,
            add_special_tokens=False,
            **self._sampling(max_tokens, pin, priority, checkpoint),
        )
        data = self._decode(await create_completion(request=req, raw_request=raw_request))
        choice = data["choices"][0]
        return CompletionResult(
            text=choice["text"],
            # The engine names a single-prompt completion request "<id>-0"; unpin needs that id.
            request_id=f"{data['id']}-0",
            finish_reason=choice.get("finish_reason", ""),
            usage=data.get("usage") or {},
        )

    @staticmethod
    def _decode(response) -> dict:
        if response is None:
            raise ClientDisconnectedError("client disconnected; LLM call cancelled")
        return json.loads(response.body.decode("utf-8"))
