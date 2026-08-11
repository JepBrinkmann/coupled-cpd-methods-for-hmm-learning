Standalone Plotly HTML for axis sweeps (`tests/output/interactive/`).

Open `index.html` or any `sweep_*.html` in a browser.

Features:
- Thesis colours / hollow markers / coupling dashes
- Log axes when the sweep JSON has `plot.log_x`
- Focus pills: **All methods** · **Coupled only** · **Baselines** (Uncoupled, BW, 1a)
- Per-sweep reading notes (informal big-O / accuracy highlights)
- Median error & time charts + heatmap tables

Regenerate from checkpoints:

```bash
.venv/bin/python -c "
from pathlib import Path
from tests.common.export_sweep_html import export_sweep_interactive_html
for p in sorted(Path('tests/output/data/sweeps').glob('sweep_*.json')):
    if 'pre_brute' in p.name: continue
    export_sweep_interactive_html(p)
"
```

Also auto-exported at the end of `plot_sweep()`.
