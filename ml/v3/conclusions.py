from quality import *
cfg=json.loads((OUT/"config.json").read_text())
d=pd.read_csv(OUT/"metrics.csv")
g=d[d.source=="Galar v2"].set_index("class_id")
h=pd.read_csv(OUT/"best-curve.csv")
curves=h[h.class_id.isin([D.classes[j] for j in F])].groupby("epoch").validation_AP.mean()
lines=["# Находки · Dresden validation","",f"Лучший checkpoint — эпоха {curves.idxmax()} из {curves.index.max()}, macro-AP на фиксированном срезе выбора {curves.max():.4f}.",
"","Метрики используют evaluation_weight. TP/FP/FN ниже — наблюдённые кадры. Неуверенные положительные эталоны входят в FN. Покрытие — взвешенная доля известных пар с положительным или отрицательным решением.",
"","| Находка | Группы + / известные | TP/FP/FN | Precision | Recall | AP | Покрытие |","|---|---:|---:|---:|---:|---:|---:|"]
def fmt(x):
    return "—" if pd.isna(x) else f"{x:.3f}"
findings=list(dict.fromkeys([D.classes[j] for j in F]+["blood_fresh","worms"]))
for c in findings:
    r=g.loc[c]
    counts="/".join(str(int(r[k])) for k in ["tp","fp","fn"]) if pd.notna(r.tp) else "—"
    lines.append(f"| {c} | {r.positive_studies}/{r.studies} | {counts} | {fmt(r.precision)} | {fmt(r.recall)} | {fmt(r.AP)} | {fmt(r.coverage)} |")
lines+=["","Пустая строка метрик означает отсутствие известных исходов обоих типов либо обучающей поддержки. Для Kvasir разметка даёт только положительные известные пары. Причинный вклад качества аннотаций или размера очага этим опытом не установлен. Для оцениваемых находок наблюдаемое ограничение измеряется FP/FN и ранжированием. Пороги и checkpoint выбирались на development.","","## Короткие абляции",""]
lines.extend(f"- {tag} · {ap:.4f}" for tag,ap in cfg["pilot"].items())
(OUT/"results.md").write_text("\n".join(lines)+"\n")
task=["# Задание 01 по итогам Dresden validation","","Сохранять роли исследований и авторские определения. Объём ниже характеризует поддержку validation и служит ориентиром для поиска дополнительных независимых train-исследований.",""]
for c in findings:
    r=g.loc[c]
    if pd.isna(r.AP):
        task.append(f"- {c}: положительных исследований Dresden validation {r.positive_studies}, известных {r.studies}. Найти независимые исследования с подтверждёнными положительными и явно размеченными отрицательными примерами, уточнить применимость определения.")
    elif min(r.precision,r.recall)<.9:
        task.append(f"- {c}: AP {r.AP:.3f}, положительных исследований {r.positive_studies}, FP {int(r.fp)}, FN {int(r.fn)}. Проверить случайные ошибки этого класса из errors.json, подобрать аналогичные трудные положительные эпизоды и отрицательные из других train-записей.")
task+=["","Для мелких находок сопоставить координаты Kvasir и ошибки в small.csv; для Galar запросить рамки. В transitions.csv указаны интервалы между выбранными кадрами: восстановить контекст перехода метки по исходной train-серии. Проверять разметку с экспертом, фиксировать спорные случаи отдельно."]
(OUT/"data-request-01.md").write_text("\n".join(task)+"\n")
paired=g.loc[findings,["AP","joint_AP"]].dropna()
summary=f"На полной Dresden validation общий набор из {len(paired)} оцениваемых патологий даёт macro-AP {paired.AP.mean():.4f} против {paired.joint_AP.mean():.4f} у joint. Включены "+", ".join(paired.index)+"."
with (OUT/"results.md").open("a") as f:
    print("\n"+summary,file=f)
b=np.loadtxt(OUT/"best-batches.csv",delimiter=",",dtype=int)
summary=dict(batches=len(b),galar_frames=int(b[:,2].sum()),kvasir_frames=int(8*len(b)-b[:,2].sum()),
             known_negative=int(b[:,3].sum()),known_positive=int(b[:,4].sum()))
(OUT/"exposure.json").write_text(json.dumps(summary,indent=2))
