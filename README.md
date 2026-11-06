# smartds-ev-hc

This repository contains code to accompany the paper "Electric Vehicle Hosting Capacity 
Assessment: Comparison of Single- and Multi-feeder Methods." The project is a 
probabilistic, simulation-based comparative assessment of electric vehicle (EV) hosting 
capacity (HC) assessment for single-feeder and multi-feeder networks. 

Network data 
comes from the [SMART-DS dataset](https://data.openei.org/submissions/2981). Loading 
and solving SMART-DS circuits is done by the base library,
[smartds-opendss](https://github.com/HodgeLab/smartds-opendss). Its README covers the
dataset layout and the things that cause silent mistakes with it.

## Repository layout

| Path | Contents |
|---|---|
| `src/smartds_ev_hc/` | The study's library code |
| `scripts/substation_headroom.py` | Substation headroom compared with each feeder's |
| `scripts/classify_segments.py`, `scripts/representative_values.py` | Build `data/ev_segments.csv` from the CEC and EPA downloads |
| `scripts/build_person_days.py` | Build the CHTS person-day pool the EV travel sampler draws from |
| `scripts/run_hc.py` | The HC Monte Carlo: one block of realizations per run or Slurm array task |
| `scripts/aggregate_hc.py` | Merges the Monte Carlo's outputs into HC distributions and paired differences |
| `scripts/plot_hc.py` | Plots each metric's distribution: per configuration (histogram and CDF), and the configurations' CDFs overlaid |
| `data/` | `ev_segments.csv` and `cec_bev_segments_2020_2025.csv` (committed); the person-day pool (built locally) |
| `tests/` | `conftest.py` is copied from the base; `needs_data` tests skip without the dataset |

## Usage
### Installation & Setup

```bash
pip install -e ".[dev]"
```

This installs `smartds-opendss` from the tag pinned in `pyproject.toml`. To work on the
base at the same time, install your checkout over it:

```bash
pip install -e ../smartds-opendss
```

To check formatting and run the tests before every push, turn on the hook once per
clone:

```bash
git config core.hooksPath .githooks
```

The dataset is not in the repository. Pass `--root` or set `$SMART_DS_ROOT`.

### Running

```bash
python scripts/run_hc.py --substation p15uhs26_1247 --config A --scenario unmanaged \
    --first 0 --count 10
```

## Data

Three inputs are not in the repository.

| Input | Source | Used by |
|---|---|---|
| CEC New ZEV Sales (`New_ZEV_Sales_Last_updated_07-17-2026_ada.xlsx`) | <https://www.energy.ca.gov/files/zev-and-infrastructure-stats-data> | `classify_segments.py` |
| EPA fuel economy data (`vehicles.csv`) | <https://www.fueleconomy.gov/feg/download.shtml> | `classify_segments.py`, `representative_values.py` |
| 2010–2012 California Household Travel Survey, TSDC cleansed files | <https://www.nlr.gov/tsdc> (cite as TSDC requires) | `build_person_days.py` |

The two segment tables they produce are committed, so the CEC and EPA files are needed
only to rebuild them. Rebuilding reproduces them byte for byte:

```bash
pip install -e ".[preprocess]"
python scripts/classify_segments.py --raw <dir with both downloads>
python scripts/representative_values.py --raw <dir with vehicles.csv>
```

The person-day pool is derived from survey records, so it is never committed. Build it
once before sampling EV fleets (about 45 s):

```bash
python scripts/build_person_days.py --chts <CHTS dir containing full_survey_data/>
```
