# Benchmark scoring

The scripts that scored the blog's benchmark results (MMArt-Bench, ArtEdit-Bench, MIT-Adobe FiveK), unchanged.

- `score_images.py JOBS.json OUT.jsonl [--no-lpips]`: scores finished images against their targets: L1, L2, PSNR, SSIM
  and LPIPS on 8-bit sRGB, with JarvisArt's square crops where a benchmark uses them. Each row of JOBS.json is
  `{"id", "set", "model", "image", "target", "crop"}`. It never reads a request.
- `compare.py TASKS.json SCORES.jsonl [...] --out RESULT.json`: the mean of each score per model and the paired
  differences with 95% bootstrap intervals (tasks that share a photo are resampled together). Only tasks every model
  has a score for are used.

**The rule we kept:** numbers from a sample of a benchmark are never compared with numbers published on the whole
benchmark. The blog's MMArt-Bench results use 80 tasks: a random half of the released tasks, minus every photo found
in our training data. The list of those tasks will be released with the data.

To make edits for a benchmark, run `uv run editor edit` on each task's photo and request (once the weights are out).
