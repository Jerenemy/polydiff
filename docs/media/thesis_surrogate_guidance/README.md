# Thesis Surrogate-Guidance Figures

This folder contains a reproducible figure package for the surrogate-guidance comparison:

- `unguided`
- `clean-trained surrogate`
- `noisy-trained surrogate`
- `noisy-trained surrogate + t`

Saved artifacts:

- `surrogate_guidance_case_summary.csv`
- `surrogate_guidance_pocket_summary.csv`
- `surrogate_guidance_sample_metrics.csv`
- `surrogate_guidance_metadata.json`
- `surrogate_guidance_error_bar.pdf`
- `surrogate_guidance_error_bar.png`
- `surrogate_guidance_shift_tradeoff.pdf`
- `surrogate_guidance_shift_tradeoff.png`
- `repo_ddpm_guidance_algorithms.tex`
- `repo_ddpm_guidance_algorithms.pdf`

## Regenerate

From the repo root:

```bash
.venv/bin/python docs/media/thesis_surrogate_guidance/generate_surrogate_guidance_figures.py --recompute
```

To redraw the figures from the saved CSV files without rerunning sampling:

```bash
.venv/bin/python docs/media/thesis_surrogate_guidance/generate_surrogate_guidance_figures.py --plots-only
```

## Build The Algorithm Document

From the repo root:

```bash
cd docs/media/thesis_surrogate_guidance
latexmk -pdf -interaction=nonstopmode -halt-on-error repo_ddpm_guidance_algorithms.tex
```

This produces `repo_ddpm_guidance_algorithms.pdf`, which documents the repo-specific DDPM training loop, DDPM sampler, learned guidance-model training path, and sampling-time guidance mechanism.

## Notes

- The figure uses the pocket-conditioning prior and surrogate checkpoints already present in this workspace.
- The comparison is run under `all`-step guidance so the sampler is queried on noisy intermediate states, which is the regime that exposes the clean-vs-noisy surrogate-training difference most clearly.
- The metadata file records the exact checkpoint paths and evaluation settings used for the saved CSV outputs.
