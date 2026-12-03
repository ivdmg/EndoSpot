from pathlib import Path
import json

import pandas as pd

out=Path("reports/recovery/binary")
metrics=pd.read_csv(out/"metrics.csv")
chosen=json.loads((out/"selection.json").read_text())
rows=["# Бинарные задачи Galar · проверочные исследования","",
      "Победитель каждой задачи выбран по взвешенной AP на калибровочных исследованиях. В таблице показана отдельная проверочная часть. Историческая v3 подбиралась на Dresden, поэтому сравнение с ней описательное.","",
      "| Находка | Модель | Precision N/n | Recall N/n | AP N/n | AP без весов | TP / FP / FN | Доля FP на обычных N/n |",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
passed=[]
for label,model in chosen.items():
    weighted=metrics[(metrics.class_id==label)&(metrics["mode"]=="weighted")].set_index("model")
    raw=metrics[(metrics.class_id==label)&(metrics["mode"]=="raw")].set_index("model")
    for name,r in weighted.iterrows():
        counts="/".join(str(int(raw.loc[name,c])) for c in ("TP","FP","FN"))
        title=name+(" (выбрана)" if name==model else "")
        precision="—" if pd.isna(r.precision) else f"{r.precision:.4f}"
        rows.append(f"| {label} | {title} | {precision} | {r.recall:.4f} | {r.AP:.4f} | {raw.loc[name,'AP']:.4f} | {counts} | {r.ordinary_FPR:.4f} |")
    r=weighted.loc[model]
    if min(r.precision,r.recall)>=.9 and r.AP>weighted.loc["v3","AP"]:
        passed.append(label)
rows.extend(["","Критерий расширения выполнили: "+(", ".join(passed) or "ни одна находка")+".",
             "Поддержка язвы на проверке — 8 кадров из двух положительных исследований. Ангиоэктазия — 92 кадра из трёх. Поддержка в рамках Dresden ограничивает утверждения о переносе. Клиническая точность переходных меток остаётся открытой до экспертной проверки."])
(out/"results.md").write_text("\n".join(rows)+"\n")
