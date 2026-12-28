"""Optional fixed-capacity inference cache for mini. Sampling and decoding stay in Engine."""
import torch
from torch.nn import functional as F

from engine_cached import CachedEngine


class StaticEngine(CachedEngine):
    """Allocate once per batch. Keep the full prefix and append one token per layer."""
    def __init__(self, tag="mini", device="cuda", threads=2):
        if tag != "mini":
            raise ValueError("This cache has been tested only for Kronos-mini")
        super().__init__(tag, device, threads)
        self.capacity = None

    def _release(self):
        self.cache = []
        self.cross_k = self.cross_v = self.hidden = None
        self.capacity = None

    def samples(self, df, y_timestamp, *args, **kwargs):
        if self.capacity is not None:
            raise RuntimeError("Use a separate engine for concurrent inference")
        size = len(df) + len(y_timestamp)
        if not len(df) or not len(y_timestamp) or size > self.max_context:
            raise ValueError("Static inference requires a nonempty context and horizon within max_context")
        self.capacity = size - 1
        try:
            return super().samples(df, y_timestamp, *args, **kwargs)
        finally:
            self._release()

    def _reserve(self, batch):
        def buffer(x):
            out = x.new_empty((batch, x.size(1), self.capacity, x.size(-1)))
            out[:, :, :self.length].copy_(x)
            return out
        self.cache = [(buffer(k), buffer(v)) for k, v in self.cache]
        self.cross_k = buffer(self.cross_k)
        self.cross_v = buffer(self.cross_v)
        # The second head only queries the last hidden state.
        self.hidden = self.hidden[:, -1:].expand(batch, -1, -1).contiguous()

    def expand(self, count):
        self._reserve(count)

    def transformer(self, tokens, stamp, prefill=False):
        if prefill:
            logits = super().transformer(tokens, stamp, True)
            self.length = self.cross_k.size(2)
            if self.capacity is None:  # parity() has its own batched prefill
                self.capacity = self.max_context
                self._reserve(self.cross_k.size(0))
            return logits

        i = self.length
        assert i < self.capacity and stamp.size(1) == 1
        m = self.model
        x = m.token_drop(m.embedding(tokens) + m.time_emb(stamp))
        for layer, (keys, values) in zip(m.transformer, self.cache, strict=True):
            att = layer.self_attn
            norm = layer.norm1(x)
            q, k, v = (self.heads(att, proj(norm)) for proj in (att.q_proj, att.k_proj, att.v_proj))
            q, k = self.rope(att, q, k, i)
            keys[:, :, i:i+1].copy_(k)
            values[:, :, i:i+1].copy_(v)
            a = F.scaled_dot_product_attention(q, keys[:, :, :i+1], values[:, :, :i+1], dropout_p=0.)
            x = x + att.out_proj(a.transpose(1, 2).reshape(x.size(0), 1, att.d_model))
            x = x + layer.ffn(layer.norm2(x))
        self.hidden = m.norm(x)
        att = m.dep_layer.cross_attn
        self.cross_k[:, :, i:i+1].copy_(self.heads(att, att.k_proj(self.hidden)))
        self.cross_v[:, :, i:i+1].copy_(self.heads(att, att.v_proj(self.hidden)))
        self.length += 1
        return m.head(self.hidden)[:, -1, :]

    def second(self, pre):
        # Never expose unused slots. Release the large buffers before tokenizer decoding.
        keys, values = self.cross_k, self.cross_v
        self.cross_k = keys[:, :, :self.length]
        self.cross_v = values[:, :, :self.length]
        try:
            return super().second(pre)
        finally:
            if self.length == self.capacity:
                self._release()
            else:
                self.cross_k, self.cross_v = keys, values

    def parity(self, seq_len=400, steps=5):
        if self.capacity is not None:
            raise RuntimeError("Finish sampling before testing parity")
        if not (1 <= steps and 1 <= seq_len and seq_len+steps-1 <= self.max_context):
            raise ValueError("Parity test exceeds cache capacity")
        try:
            return super().parity(seq_len, steps)
        finally:
            self._release()
