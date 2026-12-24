# Releasing say48

## Python package (GitHub Actions → wheels → pip)

1. Bump the version in **both** places:
   - `pyproject.toml` (`project.version`)
   - `src/say48/sr.py` (`__version__` — re-exported from `say48/__init__.py`)
2. Commit, then tag and push:
   ```powershell
   git tag v0.1.0
   git push origin v0.1.0
   ```
3. `.github/workflows/release.yml` verifies the tag matches `pyproject.toml`,
   builds wheels (cibuildwheel: Windows/Linux/macOS, cp310–cp313) and an sdist,
   smoke-tests each wheel, and attaches everything to a GitHub Release.
4. Install from the release:
   ```powershell
   pip install https://github.com/<owner>/say48/releases/download/v0.1.0/say48-0.1.0-cp312-cp312-win_amd64.whl
   ```
   (Pick the wheel matching the user's OS/Python from the release page.)
5. To just build wheels without cutting a release, run the **Build wheels**
   workflow manually (`workflow_dispatch`); artifacts land on the run page.

Local checks before tagging:

```powershell
uv pip install -e ".[dev]"
python tools/fetch_neutts_runtime.py   # vendored NeuTTS runtime (build-time fetch)
python -m pytest -q
python -m build            # sdist + wheel sanity check
```

The release workflow runs the same fetch step before cibuildwheel and
before the sdist build, so wheels/sdists ship the runtime in
`src/say48/_neutts/`; the fetch is git-ignored in checkouts.

## Hugging Face model bundle (`model_bundle/`)

`model_bundle/` is a ready-to-upload HF model repo containing the NeuTTS GGUFs,
SpeechSR weights (exported fp32 + original checkpoint), a `manifest.json` with
SHA-256 hashes, and the self-contained `say48.ttsrx`. It deliberately contains
**no cloned voice files** (`.mtv` stays local; see `.gitignore`).

1. Regenerate/verify locally:
   ```powershell
   .venv\Scripts\python.exe tools\ttsrx.py make --embed --out model_bundle\say48.ttsrx
   .venv\Scripts\python.exe tools\ttsrx.py verify model_bundle\say48.ttsrx --check-refs
   ```
2. Upload with the `huggingface_hub` CLI or web UI, keeping the repo private
   until you've confirmed the upstream licences allow redistribution
   (NeuTTS weights are gated — see `model_bundle/README.md`).
3. Large binaries in `model_bundle/` are `.gitignore`d here on purpose; they
   belong to the HF repo, not this git repo.
