# Assignment 2 — (β-)VAE, VQ-VAE+PixelCNN, WGAN/WGAN-GP on CIFAR-10

The full pipeline (data loading, all 5 models, all metrics, both notebooks, the
Part C report, and html/pdf export) has already been verified end-to-end with
`SMOKE_TEST` on this machine — it runs without errors. What's left is the real
`FULL_RUN` (needs real GPU time) and exporting the final deliverables.

## 1. Setup

```bash
cd "/Users/aman/Documents/BITS/UDL/Assignment-2"
pip install -r requirements.txt
```

Notes from getting this working on this machine:
- If `jupyter` isn't on your PATH (it wasn't here), use `jupyter-nbconvert` directly
  instead of `jupyter nbconvert` everywhere below — same tool, just invoked as its
  own executable.
- If you hit `SSL: CERTIFICATE_VERIFY_FAILED` downloading CIFAR-10 on macOS's
  python.org build, run `"/Applications/Python 3.13/Install Certificates.command"` once.
- First run downloads CIFAR-10 (via torchvision, ~170MB) into `./data/`, and the
  first FID computation downloads Inception-V3 weights (~91MB, cached in
  `~/.cache/torch/hub/checkpoints/`). Both need internet — do this once with
  internet before relying on it on an offline lab machine (copy `./data/` and
  `~/.cache/torch/hub/` across if the WILP lab box is offline).
- `data_root` in `common/config.py` always resolves to this project's `./data`
  folder (absolute path derived from the package location), regardless of which
  directory you launch Jupyter/nbconvert from — so it's safe to run notebooks
  either from `notebooks/`/`report/` or from the project root.

## 2. Config: SMOKE_TEST vs FULL_RUN

`common/config.py` defines two configs. Each notebook has a `CONFIG = SMOKE_TEST`
line near the top of its first code cell — **edit that line to `CONFIG = FULL_RUN`
in both `notebooks/PartA_VAE_VQVAE.ipynb` and `notebooks/PartB_WGAN.ipynb` before
the real run.**

- **SMOKE_TEST** — tiny data subset, 3-5 epochs everywhere. Already verified to
  run correctly end-to-end (~1 hour wall-clock on this machine, mostly spent in
  FID's Inception-V3 forward passes, which run on CPU even though training itself
  uses MPS — see `safe_device_for` in `common/config.py`). Does **not** produce
  meaningful metric values, it only proves the code paths work.
- **FULL_RUN** — full CIFAR-10, full epoch budgets. This is the config that must
  be run on real GPU compute (the WILP lab infrastructure) to get graded metric
  values. Rough budget across all 12 model trainings: **~9–14 hours** on a
  T4/V100-class GPU (see the plan doc for the per-model breakdown). Do **not**
  run this on this laptop's CPU/MPS — it will take far longer than on a real GPU.

## 3. What to actually run, in order

```bash
cd "/Users/aman/Documents/BITS/UDL/Assignment-2"

# (a) Edit CONFIG = SMOKE_TEST -> CONFIG = FULL_RUN in the first code cell of:
#       notebooks/PartA_VAE_VQVAE.ipynb
#       notebooks/PartB_WGAN.ipynb
#     Do this on whichever machine you'll actually train on (ideally the WILP GPU box).

# (b) Run Part A fully (trains all 4 beta-VAEs + all 3 VQ-VAE/PixelCNN pairs).
#     This writes checkpoints/metrics/samples into outputs/, which Part C reads later.
jupyter-nbconvert --to notebook --execute --inplace notebooks/PartA_VAE_VQVAE.ipynb

# (c) Run Part B fully (trains WGAN + WGAN-GP).
jupyter-nbconvert --to notebook --execute --inplace notebooks/PartB_WGAN.ipynb

# (d) Run Part C — only reads outputs/metrics + outputs/samples from (b) and (c),
#     no retraining, fast. Do this only after (b) and (c) have both finished.
jupyter-nbconvert --to notebook --execute --inplace report/PartC_Report.ipynb

# (e) Export the graded deliverables.
jupyter-nbconvert --to html notebooks/PartA_VAE_VQVAE.ipynb
jupyter-nbconvert --to html notebooks/PartB_WGAN.ipynb
jupyter-nbconvert --to webpdf --allow-chromium-download report/PartC_Report.ipynb --output PartC_Report.pdf
```

Notes:
- `--inplace` re-saves each notebook with its outputs embedded, so step (e)'s
  html/pdf export (which does **not** re-execute cells) has something to render.
  If you'd rather run interactively in Jupyter Lab/Notebook instead of via
  `--execute`, that's equivalent — just make sure to save the notebook (with
  outputs) before exporting.
- Step (d)'s Part C notebook ends with a **Discussion** markdown cell containing
  bracketed placeholders (`_Fill in after inspecting..._`) for reconstruction
  error, sampling quality, and speed — write the actual comparative analysis
  there yourself after looking at the real `FULL_RUN` numbers and galleries; this
  can't be filled in until real results exist.
- The first time you run the `--to webpdf` command, it silently downloads a
  Chromium browser via Playwright (~150MB, cached in
  `~/Library/Caches/ms-playwright/`) — that's what `--allow-chromium-download`
  permits; no separate `playwright install` step is needed. Needs internet on
  first use, same as the CIFAR-10/Inception downloads.
- If that Chromium download is blocked on the lab machine, export Part C
  to HTML instead (`--to html`) and use a browser's "Print to PDF".
- Expect step (b)+(c) to take the ~9–14 hours noted above on a real GPU; step (d)
  and the exports in (e) are fast (seconds to low minutes).

