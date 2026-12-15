import argparse, json
import pandas as pd, torch
from torch.utils.data import DataLoader
from common import CXRDataset, build_model, predict_probs, compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_dir", default="annotations")
    ap.add_argument("--model", default="tb_densenet121.pt")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="test_predictions.csv")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(a.model, map_location=device))

    ds = CXRDataset(f"{a.ann_dir}/test.csv", train=False)
    probs, labels = predict_probs(model, DataLoader(ds, 16), device)

    df = ds.df.copy()
    df["tb_score"] = probs                
    df["predicted_label"] = (probs >= a.threshold).astype(int)
    df.to_csv(a.out, index=False)

    m = compute_metrics(labels, probs, a.threshold)
    json.dump(m, open("test_metrics.json", "w"), indent=2)
    print(f"[test] accuracy {m['accuracy']:.4f}  AUC {m['auc']:.4f}")
    print(f"Predictions saved to {a.out}")


if __name__ == "__main__":
    main()
