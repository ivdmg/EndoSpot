"""Emit author-assignment scores from the frozen development model."""
import argparse
from train import *


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, default=M/"best.pt")
    args = parser.parse_args()
    with (R/"thresholds.csv").open() as f:
        limits = {row["class_id"]:row["threshold"] for row in csv.DictReader(f) if row["method"]=="yolo"}
    writer = csv.writer(sys.stdout)
    writer.writerow(["path","class_id","score","threshold","decision"])
    for i in range(0,len(args.photos),8):
        batch = args.photos[i:i+8]
        for path,scores in zip(batch,predict_batch(batch,args.weights)):
            for label,score in zip(CLASSES,scores):
                t = limits[label]
                writer.writerow([path,label,float(score),t,int(score>=float(t)) if t else ""])


if __name__=="__main__":
    run()
