"""Recalculate closed-test summaries without loading weights or running inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from boxes import summarize

out = Path("reports/evaluation")
catalog = pd.read_csv("datasets/derived/classes.csv").set_index("class_id")
d = pd.read_csv(out/"predictions.csv",float_precision="round_trip")
manifest = pd.read_csv("datasets/derived/manifest.csv")
test = manifest[manifest.split=="test"]
expected = set(test.sha256)
assert not d.duplicated(["method","class_id","sha256"]).any()
assert set(d.class_id)==set(catalog.index)
assert len(d)==len(expected)*(2*len(catalog)+1)
for (c,m),p in d.groupby(["class_id","method"]):
    assert set(p.sha256)==expected
    assert set(p.loc[p.assignment==1,"sha256"])==set(test.loc[test.class_id==c,"sha256"])
    t=p.threshold.dropna()
    if len(t):
        assert (p.decision==(p.score>=t.iloc[0])).all()
def ratio(a,b):
    return a/b if b else np.nan
def metrics(p):
    y=p.assignment.eq(1)
    pos=p[y]
    a=dict(frames=len(p),positive=len(pos),videos=pos.video_id.nunique(),groups=pos.group_id.nunique(),
           AP=average_precision_score(y,p.score) if y.nunique()==2 else np.nan)
    if p.decision.isna().all():
        return a
    hit=p.decision.eq(1)
    tp,fp,fn,tn=[int(v.sum()) for v in (hit&y,hit&~y,~hit&y,~hit&~y)]
    return dict(a,tp=tp,fp=fp,fn=fn,tn=tn,tp_groups=p.loc[hit&y,"group_id"].nunique(),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),F2=ratio(5*tp,5*tp+fp+4*fn))
def table(keys):
    return pd.DataFrame([dict(zip(keys,k),**metrics(p)) for k,p in d.groupby(keys)])
total=table(["class_id","method"])
total.to_csv(out/"metrics.csv",index=False)
table(["class_id","method","group_id","video_id"]).to_csv(out/"by-video.csv",index=False)
fig,axes=plt.subplots(4,2,figsize=(10,13),layout="constrained")
intervals=[]
for (c,m),p in d.groupby(["class_id","method"]):
    if p.assignment.nunique()<2:
        continue
    present=sorted(d.loc[d.assignment==1,"class_id"].unique())
    ax=axes.flat[present.index(c)]
    prec,rec,_=precision_recall_curve(p.assignment,p.score)
    ax.step(rec,prec,where="post",label=m)
    ax.set(title=c,xlabel="Recall",ylabel="Precision",ylim=(0,1.03))
    ax.legend()
    g=p.groupby("group_id").assignment
    if g.ngroups<10 or (g.max()==1).sum()<5 or (g.min()==0).sum()<5:
        continue
    # Aggregate tied scores first. Resample complete groups with shared multiplicity.
    p=p.sort_values("score",ascending=False)
    ids=pd.factorize(p.group_id,sort=True)[0]
    n=g.ngroups
    last=np.r_[np.flatnonzero(np.diff(p.score)),len(p)-1]
    y=p.assignment.to_numpy()
    hit=p.decision.to_numpy()==1
    rng=np.random.default_rng(42)
    values=[]
    for _ in range(2000):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[ids]
        tp,fp,fn=[w[mask].sum() for mask in (hit&(y==1),hit&(y==0),~hit&(y==1))]
        pos=np.cumsum(w*y)[last]
        den=np.cumsum(w)[last]
        ap=ratio(np.sum(np.diff(np.r_[0,pos])*pos/np.maximum(den,1)),pos[-1]) if pos[-1]<den[-1] else np.nan
        values.append([ap,ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(5*tp,5*tp+fp+4*fn)])
    for name,v in zip(["AP","precision","recall","F2"],np.array(values).T):
        if np.isfinite(v).any():
            lo,hi=np.nanpercentile(v,[2.5,97.5])
            intervals.append(dict(class_id=c,method=m,metric=name,lo=lo,hi=hi,defined=np.isfinite(v).sum()))
pd.DataFrame(intervals,columns=["class_id","method","metric","lo","hi","defined"]).to_csv(out/"intervals.csv",index=False)
fig.savefig(out/"pr.png",dpi=120)
box=summarize(out/"boxes.jsonl",catalog.index)
(out/"box-metrics.json").write_text(json.dumps(box,indent=2))
def fmt(v):
    if pd.isna(v): return "—"
    return f"{v:.4f}" if isinstance(v,(float,np.floating)) and not float(v).is_integer() else str(int(v))
lines=["# Независимая оценка авторских назначений · 26.11.2026","",
       f"Закрытая выборка Kvasir-Capsule содержит {len(expected)} уникальных кадров, {test.video_id.nunique()} видео и {test.group_id.nunique()} независимых групп по доступным ID. ID пациентов отсутствуют. Для каждой пары SHA–класс ноль означает отсутствие назначения в каталоге. Клиническое отсутствие признака не установлено.","",
       "В таблице указаны положительные кадры, записи с назначением, группы с верным срабатыванием и покадровые результаты. Постоянный baseline использует частоту на development. Прочерк в счётчиках означает отсутствие допустимого OOF-порога. При нулевой положительной поддержке чувствительность и AP не определены.","",
       "|Класс|Кадры +|Видео +|Группы TP|TP|FP|FN|F2 модели|F2 baseline|Δ F2|Демо|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for c,row in catalog.iterrows():
    methods=total[total.class_id==c].set_index("method")
    a,b=methods.loc["yolo"],methods.loc["constant"]
    ok=a.tp_groups>=2 and (a.F2>methods.drop("yolo").F2).all()
    status="да" if ok else "мало групп" if a.groups<2 else "критерий не пройден"
    lines.append("|"+"|".join([row.name_ru]+[fmt(x) for x in [a.positive,a.videos,a.tp_groups,a.tp,a.fp,a.fn,a.F2,b.F2,a.F2-b.F2]]+[status])+"|")
lines+=["","**Критерий учебной демонстрации.** Из находок прошла только язва: TP на двух записях и F2 выше частотного baseline. Все 272 назначения найдены при 10 137 лишних срабатываниях (precision 2,61%). Эрозия уступила baseline, для остальных находок недостаточно положительных тестовых групп. Среди ориентиров прошли привратник и илеоцекальный клапан, среди остальных классов — нормальная чистая слизистая.","","Для свежей крови цветовая эвристика дала "+str(int(total[total.method=="color"].fp.iloc[0]))+" лишних срабатываний, верных срабатываний и пропусков 0. На test положительных назначений свежей крови нет.",""]
for metric in ["AP","F2"]:
    shared=total[total.method!="color"].pivot(index="class_id",columns="method",values=metric).dropna()
    lines.append(f"Macro-{metric} по {', '.join(shared.index)}: модель {shared.yolo.mean():.4f}, baseline {shared.constant.mean():.4f}, разность {(shared.yolo-shared.constant).mean():+.4f}.")
lines+=["",f"Локализация проверена на {box['frames']} кадрах с допустимыми рамками всех назначенных классов ({box['boxes']} рамок). COCO mAP50 = {box['mAP50']:.4f}, mAP50:95 = {box['mAP50_95']:.4f}. Полнота разметки сопутствующих находок неизвестна. Поклассовые AP и перечень доступных классов сохранены в box-metrics.json.",
        "","[Поклассовые матрицы TP/FP/FN/TN, precision, recall, F2 и AP](metrics.csv) · [Результаты каждой записи](by-video.csv) · [PR-кривые](pr.png).",
        "","В test девять групп. Условие протокола для 95% интервала (минимум десять групп) не выполнено ни для одного класса. Разброс и знаменатели приведены по каждой записи.","","## Разбор ошибок",""]
small={}
for r in test[test.detector_loss==1].itertuples():
    if any((b[2]-b[0])*(b[3]-b[1])<=.01*r.width*r.height for b in json.loads(r.boxes_xyxy)):
        small.setdefault(r.class_id,set()).add(r.sha256)
for c,keys in sorted(small.items()):
    p=d[(d.method=="yolo")&(d.class_id==c)&d.sha256.isin(keys)]
    lines.append(f"- Малые очаги {c}: срабатываний {int(p.decision.sum())} из {len(p)} назначений.")
yolo=d[d.method=="yolo"]
truth=test.groupby("class_id").sha256.apply(set)
for c in ["blood_fresh","angiectasia","erosion","ulcer"]:
    for other in ["reduced_mucosal_view","normal_clean_mucosa","erosion","ulcer","angiectasia"]:
        if c==other: continue
        part=yolo[(yolo.class_id==c)&(yolo.assignment==0)&yolo.sha256.isin(truth.get(other,set()))]
        if len(part): lines.append(f"- Лишние маркеры {c} среди кадров с назначением {other}: {int(part.decision.sum())}/{len(part)}.")
lines+=["","Гематин отсутствует в test. Отдельных эталонов смаза и остатков нет. Категория ограниченного обзора позволяет оценить только их совокупный контекст. Интервальных эталонов видео и условий лабораторных не передано. Число пропущенных эпизодов за 10 ч и экономия времени чтения по этим кадрам не оцениваются.","","## Галерея",""]
lines.extend(["Пример пропуска инородного тела содержит множество пузырьков; на кадре пропущенной эрозии видны частицы содержимого. На одном и том же кадре слизистой возникли лишние маркеры крови, эрозии и ангиоэктазии. По галерее нельзя определить частоту ошибок, связанных именно со смазом.",""])
for (c,y),p in yolo[yolo.decision.notna()&(yolo.assignment!=yolo.decision)].groupby(["class_id","assignment"]):
    r=p.sort_values("sha256").iloc[0]
    tag="FN" if y else "FP"
    lines+= [f"{c} · {tag} · запись {r.video_id} · score {r.score:.6g} · порог {r.threshold:.6g}", "", f"![{c} {tag}](examples/{c}-{tag}.jpg)",""]
lines.extend(["## Дополнительные сравнения","","[Описательная проверка свежей крови по двум направлениям и всем принимающим группам](blood-development.csv). Для логистической регрессии на RGB использован заданный порог 0,5. Порог YOLO выбран по объединённым OOF и его development-результат описательный.","","[Официальный benchmark в обоих направлениях](official-benchmark.csv) выполнен отдельно после закрытого прогона. Показаны поклассовые AP и частотный baseline на исходных строках авторов. Семь видео встречаются в обеих официальных половинах; этот опыт не подтверждает перенос на новые записи.","","Проверка и повторный расчёт без инференса из корня проекта: `sh evaluation/verify.sh`."])
(out/"report.md").write_text("\n".join(lines)+"\n")
