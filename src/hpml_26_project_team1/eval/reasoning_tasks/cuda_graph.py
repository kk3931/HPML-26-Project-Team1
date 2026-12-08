"""Decode forward replayed from a CUDA graph (impl cudagraph).

A decode step of Qwen3-0.6B launches ~1,700 kernels from Python, and the GPU is idle for most
of the step while the CPU issues them. A CUDA graph records one step's kernels once and then
launches them all with a single call.

GraphedDecode runs the model's forwards for an EvictCache (patched attention, modify_forward.py):
  - prefill and eviction steps run eagerly. Whether a step evicts is decided on the host
    inside the layer, and a graph holds one fixed sequence of kernels;
  - the first decode step at a batch size runs eagerly (warmup: kernel selection, workspaces),
    the next one is captured, and later ones replay the graph;
  - a batch shrink (EvictLayer.batch_select_indices) reallocates the cache, so the graph is
    recaptured at the new batch size. Eviction rewrites the cache in place, so the graph stays
    valid across it.

A replay runs no Python, so the host-side layer counters (cumulative_length for positions,
_cur_len for eviction timing) are advanced here; capture runs the Python once without
executing kernels, so the counters are restored after it. Everything on the GPU that a step
changes (cache_seqlens, the K/V written by flash-attn, the query buffer and its write position)
is in the graph. Requires host_cache_len=True and device_q_pos=True on the cache.
"""
import torch


class GraphedDecode:
    def __init__(self, model, cache):
        assert all(l.host_cache_len and l.device_q_pos for l in cache.layers), \
            "GraphedDecode needs EvictCache(host_cache_len=True, device_q_pos=True)"
        self.model = model
        self.cache = cache
        self.stream = torch.cuda.Stream()  # graphs are captured on a side stream
        self.graph = self.static_ids = self.static_pos = self.static_logits = None
        self.graph_batch = None  # batch size of self.graph
        self.warm_batch = None   # batch size of the last eager decode step

    def __call__(self, input_ids, attention_mask=None):
        """Logits [B, 1, V] for input_ids [B, L]. The returned tensor is overwritten by the next
        replay; copy it before calling again."""
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            logits = self._step(input_ids, attention_mask)
        cur.wait_stream(self.stream)
        logits.record_stream(cur)
        return logits

    def _eager(self, input_ids, attention_mask=None):
        return self.model(input_ids, attention_mask=attention_mask, past_key_values=self.cache,
                          use_cache=True, logits_to_keep=1).logits

    def _step(self, input_ids, attention_mask):
        layers = self.cache.layers
        if input_ids.shape[1] != 1 or not layers[0].is_initialized:
            return self._eager(input_ids, attention_mask)  # prefill
        batch = input_ids.shape[0]
        # Decode steps pass no attention mask: the patched attention ignores it, and building the
        # mask reads it on the host (attention_mask.all()), which a graph cannot contain.
        if layers[0].evicts_at(layers[0]._cur_len + 1):
            return self._eager(input_ids)
        if self.graph_batch != batch:
            if self.warm_batch != batch:
                # the graph holds the pre-shrink cache alive; release it before this step
                self.graph = self.graph_batch = self.static_ids = self.static_logits = None
                self.warm_batch = batch
                return self._eager(input_ids)
            self._capture(input_ids)
        self.static_ids.copy_(input_ids)
        self.static_pos.fill_(layers[0].get_seq_length())
        self.graph.replay()
        for layer in layers:
            layer.cumulative_length += 1
            layer._cur_len += 1
        return self.static_logits

    def _capture(self, input_ids):
        layers = self.cache.layers
        saved = [(layer.cumulative_length, layer._cur_len) for layer in layers]
        self.static_ids = input_ids.clone()
        self.static_pos = torch.tensor([layers[0].get_seq_length()], device=input_ids.device)
        graph = torch.cuda.CUDAGraph()
        # position_ids too: newer transformers derive positions from cache.get_seq_length() (a host
        # int, frozen at capture) when position_ids is not given, and ignore cache_position.
        with torch.cuda.graph(graph, stream=self.stream):
            self.static_logits = self.model(
                self.static_ids, past_key_values=self.cache, use_cache=True, logits_to_keep=1,
                cache_position=self.static_pos, position_ids=self.static_pos.unsqueeze(0)).logits
        for layer, (cum, cur) in zip(layers, saved):
            layer.cumulative_length, layer._cur_len = cum, cur
        self.graph, self.graph_batch = graph, input_ids.shape[0]
