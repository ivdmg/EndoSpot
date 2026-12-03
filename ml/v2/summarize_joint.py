"""Publish the selected model's Dresden table and calibration availability."""
import json

from run_joint import OUT, pd


def run():
    selection = json.loads((OUT/"selection.json").read_text())
    name = selection["winner"]
    table = pd.read_csv(OUT/"metrics.csv")
    selected = table[(table.model==name)&(table.source=="Galar v2")].copy()
    support = pd.read_csv(OUT/"support.csv")
    train = support[support.split=="train"].groupby("class_id").positive.sum()
    for row in selected.itertuples():
        if pd.isna(row.threshold):
            missing = []
            if train[row.class_id]==0:
                missing.append("нет положительных train")
            if row.positive_studies==0:
                missing.append("нет положительных Dresden validation")
            if row.negative_studies==0:
                missing.append("нет известных отрицательных Dresden validation")
            selected.at[row.Index,"reason"] = ", ".join(missing)
    selected[["class_id","threshold","reason"]].to_csv(OUT/"thresholds.csv",index=False)
    lines = ["# Dresden validation", "",f"Выбрана модель **{name}**. Взвешенные macro-AP на общем наборе выходов:"]
    lines.extend(f"- {key} = {value:.4f}" for key,value in selection["macro_ap"].items())
    lines.extend(["","Precision и recall взвешены. В таблице приведены исходные кадры и счётчики. Группы + обозначают исследования с положительным эталоном.",
                  "", "| Класс | + кадры | Группы + / известные | TP / FP / FN / TN | Precision | Recall | AP | Причина отсутствия порога |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    def show(x, digits=3):
        return "—" if pd.isna(x) else f"{x:.{digits}f}"
    for r in selected.itertuples():
        counts = " / ".join(show(getattr(r,f"raw_{k}"),0) for k in ("tp","fp","fn","tn"))
        lines.append(f"| {r.class_id} | {r.positive} | {r.positive_studies} / {r.studies} | {counts} | {show(r.precision)} | {show(r.recall)} | {show(r.ap)} | {r.reason if pd.notna(r.reason) else ''} |")
    findings = {"angiectasia","blood_fresh","blood_hematin","erosion","erythema","foreign_body",
                "lymphangiectasia","polyp","ulcer","worms","galar_blood","galar_active_bleeding","ibd",
                "esophagitis","varices","celiac","cancer"}
    achieved = selected[(selected.precision>=.9)&(selected.recall>=.9)&selected.class_id.isin(findings)]
    lines.extend(["", "Обе цели ≥0,90 среди находок на Dresden validation: "+(", ".join(achieved.class_id) or "ни одна")+".",
                  "", "Оценки на Dresden получены на выборке подбора порога. Внешняя проверка остаётся за 03."])
    (OUT/"results.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    run()
