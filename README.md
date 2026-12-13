# archival-photo-restoration

EECE 693 — Topic 10: Restoration and Historically Grounded Colorization of Archival Photographs.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout

Data is **never committed** (`data/` is git-ignored). Everyone keeps a local copy with exactly this structure so paths in code work on every machine.

```
data/
  matson/
    images/{id}.jpg             mid-res JPGs from loc.gov (id = LoC item id, e.g. mpc2004001234)
    metadata.jsonl              raw LoC API records, one per line (+ _id, _image_url, _master_url, is_stereograph)
  realold/                      Pik-Fix RealOld (200 real old photos + expert restorations)
    degraded/{name}.png
    restored/{name}.png         same file name as its degraded pair
  clean_source/                 clean color images used to synthesize training pairs (Person Y)
  synthetic/
    clean/{id}.png              clean color target
    degraded/{id}.png           grayscale + simulated degradation (model input)
    masks/{id}.png              binary mask of structured damage (scratches, cracks, tears)
    params.jsonl                degradation types + parameters + seed per {id}
  labels/
    matson_degradation_labels.csv   one row per image, 0/1 column per degradation type, labeler
```

Naming rules: file stems are IDs (no spaces); the same ID links an image across `clean/`, `degraded/`, `masks/` and `params.jsonl`.

## Scripts

| Script | What it does |
|---|---|
| `scripts/matson_scraper.py` | Downloads Matson metadata + images from the loc.gov JSON API. Resumable, rate-limited (~20 req/min API limit — don't remove the delays). |
| `scripts/label_matson.py` | Keyboard tool for hand-labeling degradation types on a fixed random sample of Matson images; one CSV per labeler in `data/labels/`, `--summary` gives counts and Cohen's kappa agreement. |
| `scripts/degrade.py` | Degradation simulator: clean color → grayscale → degradations with severity 0–1. Writes `data/synthetic/` (clean, degraded, masks, params.jsonl). Reproducible per image, resumable. |
| `scripts/make_split.py` | Downloads the colour originals listed in `matson.csv` (slides + autochromes, same selection as `baseline.py`) and writes the shared, committed train/val/test split `splits/colour_split.csv` (80/10/10, stratified by autochrome, seed 693). All models report test numbers on these ids. |

### Degradation taxonomy

Shared by the simulator and the Matson hand labels (`data/labels/`), so synthetic and real damage can be compared. Every type has a **severity in [0, 1]** (0 = barely visible, 1 = heaviest).

| Type | What it simulates |
|---|---|
| `fade` | fading / contrast loss, lifted blacks |
| `noise` | additive noise, film-grain style |
| `blur` | defocus or motion blur |
| `scratches` | thin curved lines, mostly vertical *(in mask)* |
| `dust` | dust / speckle *(in mask)* |
| `cracks` | glass-plate breaks, long near-straight lines *(in mask)* |
| `emulsion_loss` | ragged patches where the emulsion flaked off *(in mask)* |
| `jpeg` | digitization / compression artifacts |

All of the above are in the default random pool. `tone` (sepia cast) exists but is opt-in only (`--types tone`): it adds color to the colorizer's input, and the real tone of Matson scans is measured in the EDA (distance from neutral gray in Lab) rather than hand-labeled.

```
python scripts/degrade.py --src data/clean_source --out data/synthetic                       # 1-4 random types, random severity
python scripts/degrade.py --src data/clean_source --out data/syn_blur_0.5 --types blur --severity 0.5   # robustness sweep
python scripts/degrade.py --figure path/to/image.jpg                                         # figures/degradation_examples.png
```

```
python scripts/matson_scraper.py --max-items 50                     # smoke test
python scripts/matson_scraper.py --max-items 3000 --random-pages    # real run (~1 h)
```

If `www.loc.gov` answers the script with a 403 Cloudflare check (it does from some networks), save the metadata pages from a browser and let the script do the images (`tile.loc.gov` accepts scripts):

```
python scripts/matson_scraper.py --max-items 3000 --random-pages --print-page-urls   # writes data/matson/pages_to_save.txt
# open each URL in a browser, save it as the listed name into data/matson/raw_pages/
python scripts/matson_scraper.py --max-items 3000 --pages-dir data/matson/raw_pages  # builds metadata.jsonl + downloads images
```

## Experiment scripts

Run these from the root of the repository. For the scored experiments, we use the same data split and scoring function in `condcolor/protocol.py`. The `*_stats.py` scripts contain the statistical comparisons.

| Script | Description |
|---|---|
| `fetch_missing.py` | Downloads the remaining images in the split that were missed by the original ingest script. |
| `hint_probe.py --ckpt --tag` | Runs the hint probe from #41 on a given checkpoint. Use a different tag to keep the previous results. |
| `bits.py` | Shifts the plain fine-tuned output using the true global cast quantised to K codewords. |
| `regions.py` | Tests spending the same number of bits on SLIC regions instead of a single global cast. |
| `finetune_cast.py` | Fine-tunes SIGGRAPH17 using the global cast as a dense colour hint at different quantisation levels. |
| `cast_stats.py` | Compares trained cast conditioning with shifting the output afterwards. |
| `cast_bestof.py` | Picks the best of 8 or 64 cast renders for each photo. Can run on different splits. |
| `finetune_code.py` | Trains an encoder, hint decoder and SIGGRAPH17 together using a learned b-bit code. |
| `finetune_mcl.py` | Trains K candidate hints using multiple-choice learning. Only the closest output contributes to the loss. |
| `cache_candidates.py` | Caches candidate renders and their scores so we don't have to regenerate them for each experiment. |
| `diversity.py` | Measures differences between candidate renders and tests picking from random subsets. |
| `lumcast.py` | Tests global, linear and binned brightness-dependent casts at the same bit budgets. |
| `brightness_bestof.py` | Best-of-K results for the brightness-dependent representations. |
| `finetune_lum.py` | Trains a model with separate colour hints for the dark and light ends of an image. |
| `lum_stats.py` | Compares the brightness-conditioned and global cast models. |
| `rep_stats.py` | Statistical comparisons for the different colour representations. |
| `questions.py` | Runs the twenty questions simulations using the cached renders and different answer noise models. |
| `q_stats.py` | Statistical comparisons for the questions experiments. |
| `sflip_stats.py` | Comparisons using session-matched random flip probabilities. |
| `fusion.py` | Tries adding DDColor's local colour to the cast output without training another model. |
| `local_pick.py` | Uses the original photo to pick the best available output in each SLIC region. |
| `fusion_net.py` | Trains a small UNet to predict local colour corrections. |
| `sprc.py` | Tests a frozen ResNet18 with regression and classification residual heads. |
| `render_auto.py` | Generates automatic outputs for residual training on the train and validation splits. |
| `pair_stats.py` | Paired Wilcoxon tests and bootstrap confidence intervals between result files. |
| `contact_sheet.py` | Makes side-by-side comparisons from output folders. |
| `finetune_click.py` | Trains the cast model with additional local colour clicks. |
| `click_probe.py` | Checks how the model responds to different click colours and how far the changes spread. |
| `region_edit.py` | Simulates local colour corrections to SLIC regions. |
| `region_edit2.py` | Adds guided filtering, propagation to neighbouring regions and region suggestions based on model disagreement. |
| `region_edit3.py` | Tests partial chroma replacement and two-hop propagation. |
| `region_edit4.py` | Compares SAM and SLIC regions using the same information budget. |
| `sam_view.py` | Generates and caches SAM regions for the Tier B examples. |
| `bits_figure.py` | Plots test dE against the number of bits supplied for each method. |
| `showcase.py` | Runs a photo through cast selection, residual refinement and manual region or magic-wand corrections. |
| `pair_stats.py --by-source / --subset` | Compare errors by source or run paired tests on photographic or hand-coloured originals separately. |
| `explain.py` | Generates saliency maps for the automatic model and hint gain maps for the cast model. |
| `robustness.py --model ours` | Runs the degradation sweep on our four pipelines using the test split. |
| `efficiency_ours.py` | Measures parameters, runtime, VRAM and GPU power for each part of the pipeline. |
