# ContrastIoT

Code and results for the paper **"Beyond Black-Box Alerts: Hierarchical Retrieval-Augmented
Reasoning for Interpretable IoT Intrusion Detection"**, *Journal of Information Security and
Applications* (see [Citation](#citation)).

ContrastIoT learns flow embeddings with a self-supervised contrastive encoder, stores labelled
training flows in two FAISS memories, and classifies each flow with a three-layer cascade:
a nearest-neighbour benign filter (Layer 1), an LLM that classifies and explains escalated flows
from the retrieved neighbours, accepted only when the neighbours support its label (Layer 2), and
a distance-weighted k-NN fallback that flags low-confidence outputs (Layer 3).

## Repository layout

```text
config/              protocol.yaml (seeds, splits, threshold grids, budgets) and one file per dataset
src/contrastiot/     the method
  data.py            splits and preprocessing
  encoder.py         FlowEncoder, augmentations, NT-Xent loss
  memory.py          dual FAISS memories, tie-aware adaptive vote, weighted vote
  llm.py             prompts, LLM client, answer parsing
  pipeline.py        the cascade, Algorithm 1 and adjusted confidence
  sampling.py        selection of the LLM evaluation subsets
experiments/         one script per step (below)
tests/               unit tests on toy data
data/                dataset files (not distributed; see data/README.md)
results/             all results of the paper (below)
run_all.sh           runs the whole pipeline
```
## Protocol in brief

- Splits: stratified 80/20 train/test, then a stratified 10 % validation hold-out of the training
  split; preprocessing (signed log + standardisation) fitted on the training split only.
- Seeds 42, 13, 123, 777, 2026 for the encoder and all LLM-free analyses; LLM experiments use seed 42.
- Thresholds γ_bin, γ_llm, γ_knn are selected on 1,000 validation flows per dataset and applied once
  to 2,000 test flows per dataset (95 % bootstrap CIs, 1,000 resamples).
- Settings of every component: `config/`.

## Environment used for the paper

PyTorch 2.5.1, faiss-cpu 1.13.2, Mistral 7B (Q4_K_M) and Qwen2.5-14B served with Ollama, RAGAS 0.2.15;
eight NVIDIA Quadro RTX 8000 GPUs, 64-core CPU, 425 GB RAM.

## Citation

If you use this code or these results, please cite:

> M. Driss, S. Ben Atitallah, W. Saidam, and W. Boulila, "Beyond Black-Box Alerts: Hierarchical
> Retrieval-Augmented Reasoning for Interpretable IoT Intrusion Detection," *Journal of Information
> Security and Applications*, 2026.

```bibtex
@article{driss2026beyond,
  title   = {Beyond Black-Box Alerts: Hierarchical Retrieval-Augmented Reasoning for Interpretable {IoT} Intrusion Detection},
  author  = {Driss, Maha and Ben Atitallah, Safa and Saidam, Wahaj and Boulila, Wadii},
  journal = {Journal of Information Security and Applications},
  year    = {2026}
}
```

Volume, article number and DOI will be added on publication.

## License

MIT (see `LICENSE`).
