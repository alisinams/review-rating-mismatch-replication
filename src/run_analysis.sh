#!/bin/bash
# Full analysis pipeline on whatever score files exist (run from the study root).
export PYTHONIOENCODING=utf-8
set -e
python src/s07_rates.py
python src/s08_variance.py
python src/s09_validation.py
python src/s09b_variance_good.py
python src/s11_drivers.py
python src/s12_cluster_mismatch.py
python src/s15_numbers.py > logs/numbers.log
python src/s14_tables.py
python src/s13_figures.py design landscape variance agreement validation quant clusters drivers
echo ANALYSIS_DONE
