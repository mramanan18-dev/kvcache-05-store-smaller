"""EdgeLayer K5 · Is loading a saved KV cache faster than recomputing it?

Arithmetic only, no model is run. Works for any Hugging Face model config.

    python load_vs_recompute.py                                 # Llama 3.1 8B example from the post
    python load_vs_recompute.py --config path/to/config.json --tokens 32768 --tflops 989

Recompute time = prefill operations / (peak TFLOPS x utilisation)
    prefill ops ~ 2 x weights x tokens  +  2 x tokens^2 x (heads x head_dim) x layers   (causal attention)
Load time      = cache bytes / shelf speed   (+ unpack time if compressed)
"""
import argparse, json

# Llama 3.1 8B (from its config.json); 7.5e9 weights excluding embeddings
LLAMA31_8B = dict(num_hidden_layers=32, num_key_value_heads=8, num_attention_heads=32,
                  hidden_size=4096, head_dim=128, n_weights=7.5e9)

# typical round-number speeds in GB/s (not measurements)
TIERS = [("CPU memory, PCIe 5", 50), ("CPU memory, PCIe 4", 25),
         ("NVMe SSD, Gen 5", 14), ("NVMe SSD, Gen 4", 7),
         ("Network storage, 5 GB/s", 5), ("Network storage, 2 GB/s", 2), ("Network storage, 0.5 GB/s", 0.5)]


def kv_bytes(cfg, tokens, bytes_per_number=2):
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * hd * tokens * bytes_per_number


def prefill_ops(cfg, tokens):
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    d_attn = cfg["num_attention_heads"] * hd
    return 2 * cfg["n_weights"] * tokens + 2 * tokens ** 2 * d_attn * cfg["num_hidden_layers"]


def analyse(cfg=LLAMA31_8B, tokens=32768, tflops=989, util=(0.6, 0.4),
            kvtc_ratio=20, kvtc_ref=(0.267, 8 * 8192, 40),
            laptop_tok_s=(150, 50), laptop_ssd=(7, 3)):
    gb = kv_bytes(cfg, tokens) / 1e9
    ops = prefill_ops(cfg, tokens)
    rec = tuple(ops / (tflops * 1e12 * u) for u in util)              # fast, slow
    # KVTC unpack time: paper's 267 ms for 8 x 8k tokens on a 40-layer model, scaled by tokens and layers
    t_ref, n_ref, l_ref = kvtc_ref
    dec = t_ref * tokens / n_ref * cfg["num_hidden_layers"] / l_ref
    return dict(cache_GB=gb, prefill_ops=ops, recompute_s=rec,
                break_even_GBps=(gb / rec[1], gb / rec[0]),
                tiers=TIERS, kvtc_decode_s=dec,
                kvtc_break_even_GBps=(gb / kvtc_ratio / (rec[1] - dec), gb / kvtc_ratio / (rec[0] - dec)),
                laptop_recompute_s=(tokens / laptop_tok_s[0], tokens / laptop_tok_s[1]),
                laptop_load_s=(gb / laptop_ssd[0], gb / laptop_ssd[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config"); p.add_argument("--tokens", type=int, default=32768)
    p.add_argument("--tflops", type=float, default=989); p.add_argument("--weights", type=float)
    a = p.parse_args()
    cfg = dict(LLAMA31_8B)
    if a.config:
        cfg = json.load(open(a.config))
        cfg["n_weights"] = a.weights or 12 * cfg["num_hidden_layers"] * cfg["hidden_size"] ** 2  # rough if not given
    r = analyse(cfg, a.tokens, a.tflops)
    print(f"KV cache: {r['cache_GB']:.2f} GB   prefill: {r['prefill_ops']:.2e} ops")
    print(f"Recompute: {r['recompute_s'][0]:.2f} to {r['recompute_s'][1]:.2f} s (60% to 40% of peak)")
    print(f"Break-even shelf speed: {r['break_even_GBps'][0]:.2f} to {r['break_even_GBps'][1]:.2f} GB/s")
    for n, bw in TIERS:
        print(f"  {n:28s} {r['cache_GB']/bw:6.2f} s   at 20x: {r['cache_GB']/20/bw + r['kvtc_decode_s']:5.2f} s")
    print(f"KVTC 20x break-even: {r['kvtc_break_even_GBps'][0]:.2f} to {r['kvtc_break_even_GBps'][1]:.2f} GB/s")
    print(f"Laptop: recompute {r['laptop_recompute_s'][0]/60:.1f} to {r['laptop_recompute_s'][1]/60:.1f} min, "
          f"load {r['laptop_load_s'][0]:.2f} to {r['laptop_load_s'][1]:.2f} s")
