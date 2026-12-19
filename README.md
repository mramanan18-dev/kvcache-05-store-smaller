# edgelayer-k5-store-smaller

Code for the EdgeLayer post "Store it smaller: when saving the cache beats recomputing it".
Everything here is arithmetic or synthetic data. No model is run (my own measurements come in the last post of the series).

| File | What it does |
|---|---|
| `load_vs_recompute.py` | Load-vs-recompute calculator for any Hugging Face `config.json`: cache size, prefill time on a GPU, load time per shelf, break-even speed, KVTC at 20× |
| `pca_toy.py` | Synthetic PCA toy: plain rounding vs rotate-then-round vs PCA (same bits) vs PCA (bits by importance), 1 to 4 bits, 3 seeds |
| `make_figures.py` | Draws every figure and table in the post into `figures/` |

```bash
pip install numpy scipy matplotlib
python load_vs_recompute.py                      # Llama 3.1 8B at 32,768 tokens
python load_vs_recompute.py --config config.json --tokens 16384 --weights 1.5e9
python pca_toy.py
python make_figures.py
```

Licence: MIT for code, CC BY 4.0 for figures and tables.
