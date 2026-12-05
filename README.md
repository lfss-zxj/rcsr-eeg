# RCSR EEG

Code for the source-ablation and cross-view analyses in the RCSR paper. The two
main views are subject-wise z-score normalization (ZS) and Euclidean alignment
(EA). The entry point is `run.py`.

## Setup

Python 3.10 was used. Install dependencies with:

    pip install -r requirements.txt

The datasets are not included. BCICIV-2a is at
[BCI Competition IV](https://www.bbci.de/competition/iv/), HGD at the
[HGD repository](https://github.com/robintibor/high-gamma-dataset), and SEED
at the [SEED site](https://bcmi.sjtu.edu.cn/home/seed/) (access by request).
The loaders expect prepared `.npz` files in `data/processed/`, or in
`$RCSR_DATA/processed/` if `RCSR_DATA` is set. Create that folder locally.

## Running

First run source ablation for each dataset and view. For example:

    python run.py saa --dataset BCICIV-2A --view zs --out logs/bciciv2a_zs.txt
    python run.py saa --dataset BCICIV-2A --view ea --out logs/bciciv2a_ea.txt

Then use the logs for the ranking and model comparisons:

    python run.py ranking --log-zs logs/bciciv2a_zs.txt --log-ea logs/bciciv2a_ea.txt --n 9 --tag BCICIV-2A --out out/rank_bc
    python run.py interaction --log-zs logs/bciciv2a_zs.txt --log-ea logs/bciciv2a_ea.txt --n 9 --out-csv out/S1_bc.csv

Other subcommands are `lmm`, `scfr`, `regret`, `ksweep`, `factor` and `csp`.
Run `python run.py <subcommand> --help` for their arguments. The
`regret` command has `split-half`, `full-sample` and `session` protocols.
