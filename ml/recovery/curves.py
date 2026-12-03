from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out=Path("reports/recovery/binary")
curves=pd.read_csv(out/"curves.csv")
fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
for (label, rows),(ap,loss) in zip(curves.groupby("class_id"),axes):
    for name, group in rows.groupby("model"):
        ap.plot(group.epoch,group.weighted_AP,marker="o",label=name)
        loss.plot(group.epoch,group.last_batch_BCE,marker="o",label=name)
    ap.set(title=label,ylabel="Calibration weighted AP",xlabel="Epoch")
    loss.set(title=label,ylabel="Last batch BCE",xlabel="Epoch")
    ap.legend()
fig.savefig(out/"curves.png",dpi=150)
