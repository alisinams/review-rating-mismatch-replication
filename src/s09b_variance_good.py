"""Robustness of the variance decomposition: only instruments whose Youden index on the CT
reviews is at least 0.5 (runs after s09_validation.py)."""
import json
import pandas as pd
from s08_variance import decompose, PRIMARY_DEF

v = json.load(open('results/validation.json'))
ct = v['polarity_ct']
good = sorted(k for k, x in ct.items() if x['tpr_neg'] - x['fpr_neg'] >= 0.5 and k != 'olmo2-1b-q4#P1')
app = pd.read_csv('results/rates_app.csv')
app = app[app.instrument.isin(good)]
out = {'instruments': good}
for ds in ('c1s', 'c2s'):
    ar = app[app.dataset == ds]
    out[f'variance_{ds}'] = decompose(ar)
    out[f'variance_rule_{ds}'] = decompose(ar[ar.definition == PRIMARY_DEF], formula='y ~ C(instrument) + C(app)')
json.dump(out, open('results/variance_good.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:1500])
