# Overnight sweeps — start / stop / resume

Long parameter sweeps live in `tests/overnight/run_overnight.sh`. Prefer running them
as a **systemd user service** so they survive Cursor / terminal crashes and
can be **memory-capped** (leave RAM free for interactive work).

Machine reference (this box): **~14 GiB RAM**. Half ≈ **`7G`**.

---

## Quick reference

| Action | Command |
|--------|---------|
| Status | `systemctl --user status thesis-weekend.service` |
| Stop (safe; checkpoints kept) | `systemctl --user stop thesis-weekend.service` |
| Follow live log | `tail -F "$(ls -t tests/output/data/overnight/run_*.log \| head -1)"` |
| List jobs | `bash tests/overnight/run_overnight.sh --list` |

All sweep JSON is under `tests/output/data/sweeps/`. Every trial is checkpointed
with `--resume`, so **stop anytime** and restart later without losing work.

---

## Start (recommended)

From the **repo root**:

```bash
cd /home/tective/Desktop/Thesis

# MEMORY_MAX: hard cap for the sweep process (systemd MemoryMax).
# Use ~half of RAM so the desktop / Cursor stay usable.
MEMORY_MAX=7G

systemd-run --user --unit=thesis-weekend \
  --property=MemoryMax=${MEMORY_MAX} \
  --setenv=THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h \
  --setenv=INCLUDE_BW=1 \
  --setenv=BW_RUNS=3 \
  --setenv=BW_MAX_TRIAL_SEC=300 \
  --setenv=RUNS=20 \
  --setenv=BW_MAX_SAMPLES=500000 \
  --setenv=OPENBLAS_NUM_THREADS=4 \
  --setenv=OMP_NUM_THREADS=4 \
  --setenv=MKL_NUM_THREADS=4 \
  --setenv=NUMEXPR_NUM_THREADS=4 \
  --setenv=MALLOC_ARENA_MAX=2 \
  bash -lc 'cd /home/tective/Desktop/Thesis && exec bash tests/overnight/run_overnight.sh --only emissions,epsilon,emission_spread,noise,samples,channels,noise_scaled,states,states_scaled,emissions_scaled >> tests/output/data/overnight/weekend.log 2>&1'
```

### Memory knobs

| Setting | Effect |
|---------|--------|
| `--property=MemoryMax=7G` | Hard ceiling. If exceeded, **only the sweep** is killed (not the whole machine). |
| `MemoryMax=5G` | Tighter; safer for heavy IDE use; may OOM sooner on large-\(D\) emissions. |
| `MemoryMax=11G` | Almost all RAM; desktop may hitch / Cursor may die under pressure. |

Change memory on a **running** unit (applies immediately):

```bash
systemctl --user set-property thesis-weekend.service MemoryMax=7G
```

Check current usage vs cap:

```bash
systemctl --user status thesis-weekend.service
# look for: Memory: … (max: 7.0G …)
```

Also keep BLAS/OpenMP at **4 threads** (as in the start command). Using all
16 cores multiplies temporary buffers and was a major cause of past OOMs.

---

## Stop

```bash
systemctl --user stop thesis-weekend.service
```

This interrupts the current trial; **completed trials are already on disk**.
The in-progress trial may need to be redone on resume (same seed / grid point).

If the unit name differs or a stray process remains:

```bash
systemctl --user list-units 'thesis-*'
# last resort:
pkill -f 'tests/overnight/run_overnight.sh' ; pkill -f 'tests.sweeps.sweep_'
```

---

## Resume (continue later)

Same as **Start** — `run_overnight.sh` always passes `--resume` to 1-D sweeps.
Existing `tests/output/data/sweeps/sweep_*.json` are loaded; finished
`(grid point × trial)` cells are skipped.

```bash
# identical to Start; safe to re-run after stop
MEMORY_MAX=7G
systemd-run --user --unit=thesis-weekend \
  --property=MemoryMax=${MEMORY_MAX} \
  --setenv=THESIS_CP_METHODS=Uncoupled,1a,1b,1h,2b,2d,3b,3h,4b,4h \
  --setenv=INCLUDE_BW=1 \
  --setenv=BW_RUNS=3 \
  --setenv=BW_MAX_TRIAL_SEC=300 \
  --setenv=RUNS=20 \
  --setenv=BW_MAX_SAMPLES=500000 \
  --setenv=OPENBLAS_NUM_THREADS=4 \
  --setenv=OMP_NUM_THREADS=4 \
  --setenv=MKL_NUM_THREADS=4 \
  --setenv=NUMEXPR_NUM_THREADS=4 \
  --setenv=MALLOC_ARENA_MAX=2 \
  bash -lc 'cd /home/tective/Desktop/Thesis && exec bash tests/overnight/run_overnight.sh --only emissions,epsilon,emission_spread,noise,samples,channels,noise_scaled,states,states_scaled,emissions_scaled >> tests/output/data/overnight/weekend.log 2>&1'
```

If systemd says the unit still exists:

```bash
systemctl --user reset-failed thesis-weekend.service
# then Start again
```

Bump trial count later (appends new seeds; does not wipe old ones):

```bash
# e.g. extend from 20 → 30 runs
--setenv=RUNS=30   # in the systemd-run block above
```

---

## Logs

| File | Role |
|------|------|
| `tests/output/data/overnight/weekend.log` | Append-only master log (all restarts) |
| `tests/output/data/overnight/run_YYYYMMDD_HHMMSS_only.log` | One file per overnight invocation |

Always tail the **newest** run log (restarts create a new file):

```bash
tail -F "$(ls -t tests/output/data/overnight/run_*.log | head -1)"
```

---

## Job list (what `--only` runs)

| Phase | Job id | Notes |
|-------|--------|--------|
| 1 | `emissions` | \(D\) grid → 150, **isolated** = fixed \(m\) (sparse JPT at high \(D\)) |
| 1 | `epsilon` | Dirichlet \(\varepsilon\) |
| 1 | `emission_spread` | emission width |
| 1 | `noise` | SNR log \([0.5,4096]\) + clean \(\sigma_n=0\); NSR \(\le 2\) |
| 1 | `lambda_T` | legacy PINV_BCD (skipped when `SKIP_LEGACY_BCD=1`) |
| 2 | `samples` | \(m\) up to \(10^7\) |
| 2 | `channels` | \(N\) up to 97 (truncated; was 200) — **slow** (\(N\times m\) sampling) |
| 2 | `hard_variants` | legacy BCD (skipped when `SKIP_LEGACY_BCD=1`) |
| 2 | `spread_lambda` | legacy PINV \(\lambda_T\) curves |
| 2 | `spread_lambda_structured` | legacy Structured \(\lambda_T\) curves |
| 2 | `alpha_lambda_structured` | \(\alpha\times\lambda\) heatmap (**no BW**) |
| late | `noise_scaled` | same SNR grid with \(m \propto (1+1/\mathrm{SNR})\) |
| late | `states` | \(K=2..9\) isolated resume (finish \(K=9\) gaps; BW already mostly done) |
| last | `states_scaled` | same \(K\) grid with \(D\ge 5K\), \(m\propto K\) |
| last | `emissions_scaled` | same \(D\) grid with \(m\propto D^3\) |

Defaults in the weekend recipe: `THESIS_CP_METHODS` promising panel,
`RUNS=20`, `M=1e6`, `INCLUDE_BW=1`, `BW_RUNS=3`, `BW_MAX_SAMPLES=500000`,
`BW_MAX_TRIAL_SEC=300` (adaptive BW skip for large `m`).
Optional: `SKIP_SCALED=1` drops companion scaled sweeps; `SKIP_CHANNELS=1` drops \(N\) sweep.
Override with `--setenv=…` or env vars documented in `tests/overnight/run_overnight.sh`.

Subset example (only finish emissions, then stop):

```bash
# change --only to: emissions
```

---

## Foreground / nohup (no memory cap)

Useful for debugging; **does not** isolate RAM from the desktop:

```bash
bash tests/overnight/run_overnight.sh --list
bash tests/overnight/run_overnight.sh --only emissions
nohup bash tests/overnight/run_overnight.sh --phase 1 >> tests/output/data/overnight/nohup.log 2>&1 &
```

Prefer the **systemd** recipe above for multi-hour runs.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Log file not updating | Tailing an old `run_*.log` | `ls -t tests/output/data/overnight/run_*.log \| head -1` |
| Sweep dies; Cursor fine | Hit `MemoryMax` | Raise slightly, or lower `BW_MAX_SAMPLES` / skip large-\(D\) points |
| Whole machine freezes / Cursor dies | No cap / too high `MemoryMax` + BLAS×16 | Use `MemoryMax=7G` and 4 BLAS threads |
| Unit fails to start | Stale failed unit | `systemctl --user reset-failed thesis-weekend.service` |

Progress snapshot (CPD trial counts):

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
for p in sorted(Path("tests/output/data/sweeps").glob("sweep_*.json")):
    d = json.loads(p.read_text())
    print(f"{p.name}: completed={d.get('n_trials_completed')}  "
          f"bw={ (d.get('meta') or {}).get('include_bw') }  "
          f"runs={ (d.get('meta') or {}).get('n_trials') }")
PY
```
