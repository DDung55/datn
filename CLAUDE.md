# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Deployment side of a graduation thesis (DATN): a lightweight classifier for BreakHis breast-histopathology images (0 = benign / lành tính, 1 = malignant / ác tính) built with knowledge distillation. The Teacher is ResNet-50 and the Student KD is MobileNetV2. A Student Baseline (MobileNetV2 without KD) is kept for comparison.

The models were trained elsewhere; the notebook and training loop are not in this repo. The repo contains the trained weights, a Streamlit web app for doctors, and a CPU benchmark script. References such as "Bước 13/14.3/14.4", "Bảng 3.10" and "Mục 2.6.3" point to steps, tables and sections of the thesis document. There is no test suite or lint config.

The folder is a git repo meant for deploying the web app to the cloud (Streamlit Community Cloud). `.gitignore` keeps only what `app.py` needs. These stay local and are not pushed:
- `anh_thu/`
- the Teacher and Baseline weights
- the benchmark: `do_toc_do.py`, `code/`, `ket_qua_do.csv`
- the `ban_cu_*` archives

`requirements.txt` pins the tested versions, uses the CPU-only PyTorch index, and pins `streamlit==1.68.0` because the CSS depends on that DOM.

## Commands

Everything runs on the global Python 3.14 through the `py` launcher (streamlit 1.68, torch 2.15 CPU, torchvision, pandas, pillow, psutil, jinja2). No venv is used. Run from the repo root:

```
py -3.14 -m streamlit run app.py      # web app, http://localhost:8501 (settings in .streamlit/config.toml)
py -3.14 do_toc_do.py kd              # benchmark one model: kd | baseline | teacher
py -3.14 -m py_compile app.py mo_hinh_app.py du_lieu.py do_toc_do.py   # only available automated check
```

## Architecture

### Shared preprocessing: two copies of `du_lieu.py`
- `du_lieu.py` (root) is imported by `mo_hinh_app.py` and `ban_cu_buoc14/`. `code/du_lieu.py` is imported by `do_toc_do.py` via `sys.path`. **The two files are identical and must stay that way.**
- Inference must use `doc_anh()` (pre-resizes the 700×460 originals to 511×336) followed by `tf_eval` (Resize 224×224, ImageNet normalization). This is exactly how the deployed weights were trained and evaluated, so changing either function silently invalidates every model in `mo_hinh/`.

### Weights: `mo_hinh/`
- `*_trien_khai.pt` files are bare state_dicts (deployment exports). `student_baseline_best.pt` is a training checkpoint: `{'model', 'epoch', 'chi_so_val'}`.
- Loaders accept both formats via `ck["model"] if isinstance(ck, dict) and "model" in ck else ck`. They need `weights_only=False`.
- Architectures are built with `weights=None` (no ImageNet download), and the last layer is replaced with 2 outputs: `fc` for resnet50, `classifier[1]` for mobilenet_v2.

`anh_thu/anh_mau_96/` holds one real 96-image BreakHis case used by the benchmark. The filenames encode the ground truth (`SOB_B_…` benign, `SOB_M_…` malignant) and the magnification.

### Web app: `app.py` (UI) + `mo_hinh_app.py` (model) + `giao_dien.css` (styles)
- **Model loading:** `mo_hinh_app.nap_mo_hinh()` loads only `student_kd_trien_khai.pt`. It is cached with `st.cache_resource` and does a warm-up forward pass. `du_doan()` times the whole pipeline (read, preprocess, inference), the same way as Bảng 3.10. The sidebar's parameter count and file size come from `thong_so_mo_hinh()`, which reads them from the loaded model and the weight file.
- **Decision rules:**
  - The threshold is `NGUONG = 0.5`, as in evaluation.
  - `VUNG_KHONG_CHAC = (0.40, 0.60)` gives a third outcome, "Không chắc chắn", which also shows which class the model leans toward. This band was fixed in advance; do not tune it on test results.
  - Images whose aspect ratio is more than 5% away from 700/460 are flagged (`lech_ty_le`).
- **Windows power throttling:** `tat_tiet_kiem_dien()` runs at import and switches off Windows 11 power throttling (EcoQoS) for this process only. Without it the server process can run about 3.5× slower, which distorts the displayed timings.
- **Cloud CPU quota:** `gioi_han_luong_torch()` also runs at import. On Linux it reads the cgroup CPU quota (`so_cpu_duoc_cap()`) and lowers `torch.set_num_threads` to match.
  - Why: PyTorch otherwise opens one thread per host core, and the threads stall each other.
  - Measured with a 1 vCPU cap (Windows Job Object): 0.567 s per image with the default threads vs 0.029 s with 1 thread.
  - On Windows there is no cgroup, so nothing changes and the Bảng 3.10 conditions stay intact.
- **Measured footprint of the whole app:**
  - Working set is about 445 MB after the model loads, 567 MB for one user with 96 images, and 885 MB for 3 concurrent users with 96 images each.
  - Free 512 MB / 0.1 vCPU tiers (Render, Koyeb) are too small. At 0.1 vCPU the first page takes about 100 s.
- **Layout ("digital pathology workstation"):** sidebar (model info and usage steps), navy banner, upload card, 6 KPI cards, then one results table for any number of images. There is no per-image detail view; the previous version that had one is archived in `ban_cu_chi_tiet_tung_anh/`.
- **App flow and state:**
  - Classification starts automatically on upload; there is no classify button.
  - `st.session_state.kq` maps `file_id` to a result, so each image is classified once. Results for files removed from the uploader are pruned on every run.
  - Each result stores a 176px square JPEG thumbnail as a data URI (`anh_mau()`), shown at 88×88.
  - Rows are in upload order. STT is the position in the full list and does not change when a filter is applied.
  - **Per-row "Xóa"** adds the `file_id` to `st.session_state.da_bo`. Streamlit cannot remove a single file from `st.file_uploader` from Python, so `an_chip_da_bo()` hides that file's chip with generated `nth-child` CSS. This relies on the chip order matching the order of the returned file list, which was verified on Streamlit 1.68.
  - **"Xóa tất cả"** increments `khoa_tai`, which is part of the uploader key, so the uploader resets.
  - **"Xuất CSV"** exports the rows that the current filter shows (`utf-8-sig`). The filter value is read from `st.session_state["loc"]` before the widget is drawn.
  - Each table row is a horizontal container (`dong_<file_id>`, `wrap=False`) holding an `st.html` 7-column CSS grid and an `st.button` (`bo_<file_id>`). The header row (`dau_bang`) mirrors that structure.
- **CSS pitfalls (`giao_dien.css`, read on every run and injected with `st.html`):**
  - Never write `<` followed by a letter anywhere in the file, comments included. DOMPurify then drops the whole `<style>` block and the page loses all styling.
  - `st.html` strips `<svg>`. Icons are CSS masks whose `--i-*` variables are generated by `css_bieu_tuong()` in `app.py`.
  - Horizontal containers sit inside a `stLayoutWrapper` that is exactly their height. Padding, borders and `position: sticky` must go on `[data-testid="stLayoutWrapper"]:has(> .st-key-…)`, not on the container itself.
  - Uploader text is localized through CSS pseudo-elements, and the chip list is `display: contents`.
  - Streamlit's header (`stHeader`) and the sidebar header are made transparent overlays, so the banner and the sidebar content start at the top edge. Top padding of 3.75rem is reserved only while the sidebar is collapsed (`.stApp:has([data-testid="stExpandSidebarButton"])`), so the expand button doesn't cover the banner.
  - All selectors target Streamlit 1.68 DOM; re-check the UI after upgrading Streamlit.
- **Fonts:** Inter and JetBrains Mono (OFL) are self-hosted in `static/fonts/` via `server.enableStaticServing` and `[[theme.fontFaces]]`, so the app works on a LAN without Internet.
- **Errors are hidden from users.** `main()` is wrapped in `except Exception` that shows a generic message, and the config sets `showErrorDetails = "none"`. The traceback is printed to the server console.
- **Server config:** `.streamlit/config.toml` deliberately sets no `address` or `port`, because hard-coded values can stop the app from booting on the cloud. Without an address the server listens on all interfaces at port 8501. For localhost-only use, add `--server.address localhost` when running. The config also sets headless mode, a 50 MB upload limit, the minimal toolbar and the theme.
- **Hot reload:** with `--server.fileWatcherType none`, edits to `app.py` or `mo_hinh_app.py` need a server restart. `giao_dien.css` is re-read on each rerun.

### Benchmark: `do_toc_do.py`
- Run one model per process so that RAM peaks don't mix.
- Protocol (Mục 2.6.3): 10 warm-up runs, then 50 timed runs, reporting the median and p95. It measures:
  - pure inference at 12 threads and at 1 thread
  - the full pipeline (read, preprocess, inference)
  - one sequential pass over the 96-image case
- Peak RAM comes from psutil `peak_wset`, which is Windows-only.
- Each run appends one row to `ket_qua_do.csv`.

### Archived versions (not active)
`ban_cu_chi_tiet_tung_anh/` holds the version before the workstation redesign: a single-image detail view plus a stacked per-image list. Its files are `app.py`, `mo_hinh_app.py` and `config.toml`.

`ban_cu_buoc14/` is the older Bước 14.3 version. It had two tabs: diagnosis with Student KD, and a model comparison of KD vs Baseline (`student_baseline_best.pt`) vs Teacher, with the latter two loaded lazily. Its docstrings mention `.venv` and `C:\DATN_app`, which no longer apply.

## Conventions

Identifiers are Vietnamese without diacritics. Comments, docstrings and UI text are Vietnamese with diacritics. Common terms: `du_lieu` data, `mo_hinh` model, `nap` load, `du_doan` predict, `anh` image, `trong_so` weights, `ket_qua` results, `thoi_gian` time, `trien_khai` deployment, `do_toc_do` speed measurement. UI numbers use a decimal comma (`so()` in `app.py`). CSV files are written as `utf-8-sig` so Excel displays the diacritics correctly.
