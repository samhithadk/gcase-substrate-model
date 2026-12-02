# Ambroxol → GCase → GlcCer/GlcSph model

Prototype model of the chain oral ambroxol → CSF drug level → lysosomal GCase → GlcCer/GlcSph burden,
with a check against the AiM-PD ambroxol trial and a synthetic identifiability test.

The write-up, including sources, derivations and assumptions, is in
`docs/Ambroxol-GCase-Substrate-Model_Implementation-and-Identifiability.md`.

## Status

- Parameter values are not fitted. One substrate parameter (the GlcCer K_m) is measured; the rest are
  borrowed from a published model or assumed. See the module docstring and the write-up.
- The enzyme gain is calibrated to one trial readout (CSF GCase protein, +35.2%).

## Run

```
pip install -r requirements.txt
python gcase_substrate.py            # full run; the identifiability ladder takes about 9 minutes
python gcase_substrate.py --no-fit   # self-test, trial check, sensitivity, paired arms, plot (seconds)
```

The run writes `gcase_substrate_demo.png` to the working directory.

## Contents

| Path | What it is |
|---|---|
| `gcase_substrate.py` | Model, ambroxol module, observation map, paired-arm comparison, fitting, self-test |
| `results/full_run.txt` | Console output of the full run that the write-up's numbers come from |
| `results/gcase_substrate_demo.png` | Figure from that run |
| `docs/` | The write-up |
| `requirements.txt` | Minimum package versions; the recorded run used Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 |

## Reproducibility

Noise seeds are fixed, so a rerun should reproduce `results/full_run.txt`. Fitted values in the
identifiability ladder can differ in the last digits across SciPy versions.
