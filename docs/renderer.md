# The renderer

Run 1 draws every edit with its own non-neural renderer, in training (the reward scores rendered photos) and when
editing. It applies a program of tool settings to a JPEG in a fixed order (white balance, profile and look, calibration,
exposure, contrast, highlights, shadows, whites, blacks, texture, clarity, dehaze, vibrance and saturation, curves, the
colour mixer, black and white, colour grading, sharpening, vignette, grain) on a float extended-range sRGB carrier, and
rounds to 8 bits once at the end. Rendering a person's own Lightroom settings, it lands within a median 3.6 ΔE
(CIEDE2000) of Lightroom's output.

The code is here: `run1/engine/open_items/recipe_renderer.py` (the chain), `jpath_fast.py` (the fast operators run 1
trained with), `run1/engine/translate.py` (settings into the JPEG's domain), and the operator modules they import.

## The fitted tables and models (not released yet)

Most operators were fitted to colour tables measured against Lightroom Classic, so they are data, not code. They will
be released with the weights. The code expects them in `assets/renderer/` (or `EDITOR_RENDERER_ASSETS`):

| Folder | What |
|---|---|
| `xtools/` | colour charts, tone fits, point-curve and detail operators, grain and sharpening |
| `jpath/` | the JPEG-path operators: `models_final/`, their lookup tables `ops_v2/`, the fast models `fast/models_s3g/` (the CPU tests use these) and `cfg_final.json` |
| `numeric/models/` | the fast per-tool models (clarity, dehaze, highlights, shadows, texture, vignette) |
| `tone_nets/` | three small U-Nets: `shadows.pt`, `clarity_coarse.pt`, `clarity_fine.pt` |
| `looks/` | `tables_v1/` (the 59 looks) and the look census files |
| `colour/` | the local colour-range models |
| `FULL_TOOLBOX_CFG.json`, `RESOURCE_CONTROLS.json`, `run1_SFT.json` | written by the `editor` command from the templates in `configs/run1/`, with every path in full. Run 1's code compares some of these paths as text (the look tables' folder must be named the same way in two of them), so do not edit them by hand |

Five more fitted files sit inside the code folder, where run 1's code looks for them (some of their paths are part of the
renderer's identity, so they were not moved). The renderer download will put them back there:

| Path under `run1/engine/open_items/` | What |
|---|---|
| `luts/` | 17³ lookup tables of the six Adobe profiles, measured |
| `xm_results_20261018/choice.json` | which fitted colour model each colour tool uses |
| `param_curve_fit.json` | the measured parametric tone-curve ramps |
| `range_v4/vendor/acr3_curve.json` | the base tone curve the exposure operator inverts |
| `masks_20261021/` | the local colour-range models (also linked as `assets/renderer/colour`) |

Without them the renderer refuses to start and says which file is missing. The CPU tests that need it skip.

## Why it is not differentiable

The fitted operators include gradient-boosted trees and lookup tables, so no gradient flows from the rendered photo
back to the sliders. Run 1 therefore learns from rewards on rendered photos (RL), not by backpropagating through the
renderer.
