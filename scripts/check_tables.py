"""Validate conditional late-life cohort scores and display the operational contrast."""
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parents[1]/'control_audits'
key=['cohort','stage','condition','method']
raw=pd.read_csv(p/'calce_p1_p2_lighttcn_raw.csv')
summary=pd.read_csv(p/'calce_p1_p2_lighttcn_summary.csv').set_index(key).sort_index()
stats=['rmse_pp','picp_pct','yield_pct','c_op_pct']
assert np.allclose(raw.c_op_pct,raw.picp_pct*raw.yield_pct/100,equal_nan=True)
cells=raw.groupby(key+['cell','seed'])[stats].mean().groupby(level=key+['cell']).mean()
g=cells.groupby(level=key)
calc=g.mean()
calc['min_cell_picp_pct']=g.picp_pct.min()
assert len(calc)==108 and calc.index.equals(summary.index)
np.testing.assert_allclose(calc,summary[calc.columns],atol=1e-8)
late=cells.reset_index().query('stage=="lt80" and condition=="noise_5mV" and cohort=="Protocol-QC"')
pairs=late.pivot(index='cell',columns='method',values='c_op_pct')
delta=pairs.pava_mean-pairs.sg_21
assert len(delta)==4 and (delta>0).all() and round(delta.mean(),2)==25.84
print("Verified 108 cohort-stage groups and 4 paired operational differences. Mean difference (pp)",round(delta.mean(),2))
