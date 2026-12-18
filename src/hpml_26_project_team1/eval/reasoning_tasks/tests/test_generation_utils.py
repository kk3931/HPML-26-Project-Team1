import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from generation_utils import batch_exist_generate  # noqa: E402

EOS = 20
VOCAB = 32


class CountingModel:
    """Fake causal LM: always predicts (last input token + 1), so a row emits EOS after a
    known number of steps. Records the shape of every forward pass into a shared event log."""

    def __init__(self, events):
        self.events = events
        self.generation_config = SimpleNamespace(eos_token_id=EOS, top_p=1.0, temperature=1.0)

    def _prepare_generation_config(self, _):
        return self.generation_config, {}

    def __call__(self, cur_input, attention_mask=None, past_key_values=None, use_cache=True, logits_to_keep=1):
        self.events.append(("forward", tuple(cur_input.shape)))
        next_token = cur_input[:, -1] + 1
        logits = torch.full((cur_input.shape[0], 1, VOCAB), -1e9)
        logits[torch.arange(cur_input.shape[0]), 0, next_token] = 0.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class RecordingMonitor:
    """Stands in for EnergyMonitor; logs window events and returns distinct fake energies."""

    def __init__(self, events):
        self.events = events
        self.n_ended = 0

    def begin(self, name):
        self.events.append(("begin", name))

    def end(self, name):
        self.events.append(("end", name))
        self.n_ended += 1
        return {"time_s": float(self.n_ended), "gpu_energy_j": 100.0 * self.n_ended}


def run(prompt_last_tokens, prompt_len=4, zeus=True, max_length=64, check_every=1):
    events = []
    model = CountingModel(events)
    rows = [[1] * (prompt_len - 1) + [t] for t in prompt_last_tokens]
    input_ids = torch.tensor(rows)
    energy = {}
    out = batch_exist_generate(
        model, input_ids=input_ids, max_length=max_length, do_sample=False,
        monitor=RecordingMonitor(events) if zeus else None,
        energy_out=energy if zeus else None,
        check_every=check_every,
    )
    return out, energy, events


def test_prefill_window_covers_exactly_the_full_prompt_forward():
    _, _, events = run([17, 15], prompt_len=4)

    assert events[:3] == [("begin", "prefill"), ("forward", (2, 4)), ("end", "prefill")]
    assert events[3] == ("begin", "decode")


def test_decode_window_covers_all_single_token_steps_and_closes_last():
    _, _, events = run([17, 15])

    decode = events[events.index(("begin", "decode")) + 1:]
    forwards = [e for e in decode if e[0] == "forward"]
    assert forwards and all(shape[1] == 1 for _, shape in forwards)
    assert decode[-1] == ("end", "decode")


def test_token_counts_follow_batch_shrinking():
    # Row 0 (last prompt token 17) emits 18, 19, 20=EOS: done after step 2.
    # Row 1 (last prompt token 15) emits 16 ... 20=EOS: done after step 4.
    # Decode steps 1..4 process 2, 2, 1, 1 active rows.
    _, energy, _ = run([17, 15], prompt_len=4)

    assert energy["prefill_tokens"] == 2 * 4
    assert energy["decode_tokens"] == 2 + 2 + 1 + 1


def test_energy_out_has_both_phases_from_the_monitor():
    _, energy, _ = run([17, 15])

    assert energy["prefill"] == {"time_s": 1.0, "gpu_energy_j": 100.0}
    assert energy["decode"] == {"time_s": 2.0, "gpu_energy_j": 200.0}


def test_all_rows_finish_on_first_token():
    # Both rows emit EOS at step 0: no decode steps run, decode window is empty but closed.
    _, energy, events = run([19, 19])

    assert energy["decode_tokens"] == 0
    assert events[-1] == ("end", "decode")
    assert "decode" in energy


def test_no_monitor_leaves_generation_unchanged():
    measured, _, _ = run([17, 15], zeus=True)
    unmeasured, _, events = run([17, 15], zeus=False)

    assert torch.equal(measured, unmeasured)
    assert all(e[0] == "forward" for e in events)


@pytest.mark.parametrize("check_every", [2, 3, 16])
def test_nosync_check_every_gives_same_output(check_every):
    # Rows finish at different steps (17 after 3 steps, 15 after 5, 12 after 8); finished rows
    # stay in the batch until the next check and must keep producing EOS only.
    base, _, _ = run([17, 15, 12], zeus=False)
    opt, _, events = run([17, 15, 12], zeus=False, check_every=check_every)

    # Same tokens; after the last rollout finishes the loop may run until the next check,
    # which only appends EOS columns (not counted in generate_lens, stripped when decoding).
    assert torch.equal(opt[:, :base.shape[1]], base)
    assert (opt[:, base.shape[1]:] == EOS).all() and opt.shape[1] - base.shape[1] < check_every
    forwards = [shape for kind, shape in events if kind == "forward"]
    assert forwards[1][0] == 3  # no shrinking before the first check


def test_nosync_still_shrinks_the_batch():
    _, _, events = run([17, 15, 12], zeus=False, check_every=2)

    rows = [shape[0] for kind, shape in events if kind == "forward"]
    assert rows[-1] < rows[1]


def test_ignore_eos_keeps_all_rows_to_max_length():
    events = []
    model = CountingModel(events)
    input_ids = torch.tensor([[1, 1, 1, 15], [1, 1, 1, 12]])  # pass EOS (20), stay inside VOCAB

    out = batch_exist_generate(model, input_ids=input_ids, max_length=20, do_sample=False, ignore_eos=True)

    assert out.shape == (2, 20)
    assert (out[:, 4:] == EOS).any(1).all()  # both rows produced EOS and kept going
    assert all(shape[0] == 2 for kind, shape in events if kind == "forward")  # never shrinks


def test_step_hook_runs_once_per_step_with_the_active_rows():
    events, calls = [], []
    model = CountingModel(events)
    def hook(step, rows):
        calls.append((step, rows))

    batch_exist_generate(model, input_ids=torch.tensor([[1, 1, 1, 17], [1, 1, 1, 15]]), max_length=64,
                         do_sample=False, step_hook=hook)

    forwards = [shape[0] for kind, shape in events if kind == "forward"]
    assert [step for step, _ in calls] == list(range(len(forwards)))
    assert [rows for _, rows in calls] == forwards  # 2, 2, 2, 1, 1: rows before each forward


def test_cache_stats_without_eviction_keep_everything():
    """Dense (no eviction cache): every row reports nothing evicted and the needle kept."""
    model = CountingModel([])
    stats = {}
    batch_exist_generate(model, input_ids=torch.tensor([[1, 1, 1, 17], [1, 1, 1, 15]]), max_length=64,
                         do_sample=False, cache_stats_out=stats, needle_positions=[1, 2])
    assert stats["eviction_s"] == 0.0 and stats["needle_seen_prefill"] == 1.0
    assert stats["rows"] == {r: {"kept_by_position": None, "needle_seen": 1.0, "evictions": 0} for r in (0, 1)}
    stats = {}
    batch_exist_generate(model, input_ids=torch.tensor([[1, 1, 1, 17]]), max_length=64, do_sample=False,
                         cache_stats_out=stats)
    assert stats["needle_seen_prefill"] is None and stats["rows"][0]["needle_seen"] is None
