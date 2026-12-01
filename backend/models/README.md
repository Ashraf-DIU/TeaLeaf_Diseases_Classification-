Put the files exported by Notebook 04 (`final_results/deployment_model/`) here:

- `best_model.pth`    (required)
- `model_config.json` (required for the new pipeline: it holds the preprocessing settings)
- `class_names.json`  (optional, informational)

Large checkpoints: EfficientNet-B0 (~16 MB) can be committed normally. For bigger models (e.g. RAT-GFN ~100 MB)
use Git LFS or download the file at build time from a GitHub Release
(add `RUN curl -L -o models/best_model.pth <release-url>` to the Dockerfile).
