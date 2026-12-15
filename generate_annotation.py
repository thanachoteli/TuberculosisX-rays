
import argparse, re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def collect(root, source):
    rows = []
    for p in sorted(Path(root).rglob("*.png")):
        if "CXR_png" not in p.parts:
            continue
        m = re.search(r"_([01])\.png$", p.name)
        if m:
            rows.append({"path": str(p.resolve()), "label": int(m.group(1)), "source": source})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--montgomery", required=True)
    ap.add_argument("--shenzhen", required=True)
    ap.add_argument("--out_dir", default="annotations")
    a = ap.parse_args()

    df = pd.DataFrame(collect(a.montgomery, "montgomery") + collect(a.shenzhen, "shenzhen"))
    assert len(df) > 0, "No images found - check the dataset paths"

    # Stratify on source+label so every split has both datasets and both classes
    strat = df["source"] + "_" + df["label"].astype(str)
    train, rest = train_test_split(df, test_size=0.4, stratify=strat, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5,
                                 stratify=strat.loc[rest.index], random_state=SEED)

    out = Path(a.out_dir); out.mkdir(exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} images | TB={part.label.sum()} | normal={(part.label==0).sum()}")
    df.assign(split=["train" if i in train.index else "val" if i in val.index else "test"
                     for i in df.index]).to_csv(out / "all_annotations.csv", index=False)


if __name__ == "__main__":
    main()
