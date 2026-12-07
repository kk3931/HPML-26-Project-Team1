import os

os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLM, SamplingParams
from vllm.engine import arg_utils
from vllm.ray import lazy_utils
from vllm.utils import system_utils


def _ray_is_not_active() -> bool:
    return False


lazy_utils.is_ray_initialized = _ray_is_not_active
lazy_utils.is_in_ray_actor = _ray_is_not_active
arg_utils.is_ray_initialized = _ray_is_not_active
arg_utils.is_in_ray_actor = _ray_is_not_active
system_utils.is_in_ray_actor = _ray_is_not_active

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PROMPT_TOKENS = 8192
OUTPUT_TOKENS = 96
CHUNK_SIZE = 2048
MAX_MODEL_LEN = 9216


def build_llm(
    *,
    h2o_budget_tokens: int | None = None,
    model: str = MODEL,
    max_model_len: int = MAX_MODEL_LEN,
    model_revision: str | None = None,
    enable_prefix_caching: bool | None = None,
    disable_log_stats: bool | None = None,
    h2o_observation_window: int = 32,
    h2o_query_batch_size: int = 128,
    h2o_batch_decode_queries: bool = True,
    seed: int = 0,
) -> LLM:
    kwargs = {
        "model": model,
        "dtype": "bfloat16",
        "seed": seed,
        "max_model_len": max_model_len,
        "max_num_batched_tokens": CHUNK_SIZE,
        "max_num_seqs": 1,
        "page_group_size": 4,
    }
    if model_revision is not None:
        kwargs["revision"] = model_revision
    if enable_prefix_caching is not None:
        kwargs["enable_prefix_caching"] = enable_prefix_caching
    if disable_log_stats is not None:
        kwargs["disable_log_stats"] = disable_log_stats
    if h2o_budget_tokens is not None:
        kwargs.update(
            compression_scorer="h2o",
            compression_budget_tokens=h2o_budget_tokens,
            compression_chunk_size=CHUNK_SIZE,
            compression_budget_scope="uniform",
            compression_evict_current_chunk=True,
            compression_h2o_eviction_interval=32,
            compression_scorer_options={
                "observation_window": str(h2o_observation_window),
                "query_batch_size": str(h2o_query_batch_size),
                "batch_decode_queries": str(h2o_batch_decode_queries).lower(),
            },
        )
    return LLM(**kwargs)


def make_prompt_token_ids(llm: LLM, token_count: int = PROMPT_TOKENS) -> list[int]:
    seed = llm.get_tokenizer().encode(
        "The model processes attention and memory traffic for each token. ",
        add_special_tokens=False,
    )
    token_ids = (seed * ((token_count + len(seed) - 1) // len(seed)))[:token_count]
    if len(token_ids) != token_count:
        raise RuntimeError(f"Expected {token_count} prompt tokens, got {len(token_ids)}")
    return token_ids


def generate(llm: LLM, prompt_token_ids: list[int], max_tokens: int = OUTPUT_TOKENS):
    outputs = llm.generate(
        [{"prompt_token_ids": prompt_token_ids}],
        sampling_params=SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            seed=0,
            ignore_eos=True,
        ),
        use_tqdm=False,
    )
    return outputs[0].outputs[0]