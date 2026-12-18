"""Confirm the GPU and Zeus work before spending hours on a sweep.

Checks, in order:
  1. CUDA is there and is the GPU we expect
  2. Zeus reports idle power
  3. Energy readings actually rise under load (a constant reading is worse than none)
  4. Our forward pass matches HuggingFace on a tiny model, in fp16, on the GPU
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lru.cache import LRUConfig          # noqa: E402
from lru.energy import EnergyMeter       # noqa: E402
from lru.model import LRULM              # noqa: E402


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


print("=== CUDA ===")
if not torch.cuda.is_available():
    fail("no CUDA device")
name = torch.cuda.get_device_name(0)
cc = torch.cuda.get_device_capability(0)
print(f"{name}, compute capability {cc[0]}.{cc[1]}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
if cc[0] < 8:
    print("Turing or older: no bfloat16, use --dtype float16")

print("\n=== Zeus ===")
meter = EnergyMeter(enabled=True, idle_seconds=5)
if not meter.enabled:
    fail("Zeus could not start. Energy cannot be measured on this machine.")
print(f"idle power: {meter.idle_w:.1f} W")

print("\n=== energy responds to load ===")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
torch.cuda.synchronize()
meter.start("busy")
for _ in range(200):
    a = (a @ a.T) / 1000.0
torch.cuda.synchronize()
joules = meter.stop("busy")
print(f"busy: {joules:.1f} J")
if joules is None or joules <= 0:
    fail("no energy recorded under load")

print("\n=== forward pass matches HuggingFace (fp16, GPU) ===")
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

cfg = AutoConfig.for_model("qwen2", vocab_size=128, hidden_size=64,
                           intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2,
                           max_position_embeddings=512, head_dim=16,
                           tie_word_embeddings=False)
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg).eval().half().cuda()
ids = torch.randint(0, 128, (1, 40), device="cuda")


class _Tok:
    def decode(self, x, skip_special_tokens=False):
        return ""


want = model(ids).logits[0, -1].float()
lm = LRULM(model, _Tok())
got = lm._forward(ids, 0, lm.new_cache(LRUConfig(budget=None)))[0]
diff = (want - got).abs().max().item()
print(f"max logit difference: {diff:.2e}")
if diff > 0.05:
    fail("forward pass does not match HuggingFace")

print("\nAll checks passed.")
