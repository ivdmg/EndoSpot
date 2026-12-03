import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
p=Path('reports/v3')
d=pd.read_csv(p/'best-curve.csv')
fig,axes=plt.subplots(6,6,figsize=(18,16),layout='constrained')
for (c,g),ax in zip(d.groupby('class_id'),axes.flat):
    ax.plot(g.epoch,g.train_BCE.where(g.known_pairs>0),color='#2457aa')
    ax.set_title(c,fontsize=9)
    ap=ax.twinx()
    ap.plot(g.epoch,g.validation_AP,color='#ba5213',marker='.')
    ap.set_ylim(0,1)
    ax.tick_params(labelsize=7);ap.tick_params(labelsize=7)
for ax in axes.flat[d.class_id.nunique():]: ax.set_visible(False)
fig.suptitle('Train BCE (blue, left axis) and weighted Dresden validation AP (orange, right axis) by epoch')
fig.savefig(p/'curves.png',dpi=125)
