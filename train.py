import argparse, json
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from common import CXRDataset, build_model, predict_probs, compute_metrics

SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_dir", default="annotations")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--model_out", default="tb_densenet121.pt")
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = CXRDataset(f"{a.ann_dir}/train.csv", train=True)    
    train_eval_ds = CXRDataset(f"{a.ann_dir}/train.csv", train=False)
    val_ds = CXRDataset(f"{a.ann_dir}/val.csv", train=False)
    train_loader = DataLoader(train_ds, a.batch_size, shuffle=True, num_workers=2)
    train_eval_loader = DataLoader(train_eval_ds, a.batch_size)
    val_loader = DataLoader(val_ds, a.batch_size)

    model = build_model(pretrained=True).to(device)
    n_pos = train_ds.labels.sum(); n_neg = len(train_ds) - n_pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_auc = -1
    for ep in range(1, a.epochs + 1):
        model.train(); total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward(); opt.step()
            total += loss.item() * len(x)
        sched.step()
        vp, vl = predict_probs(model, val_loader, device)
        m = compute_metrics(vl, vp)
        print(f"epoch {ep:02d} loss {total/len(train_ds):.4f} | val acc {m['accuracy']:.3f} auc {m['auc']:.3f}")
        if m["auc"] > best_auc:  # model selection uses validation only (never test)
            best_auc = m["auc"]; torch.save(model.state_dict(), a.model_out)

    model.load_state_dict(torch.load(a.model_out, map_location=device))
    results = {}
    for name, loader in [("train", train_eval_loader), ("validation", val_loader)]:
        p, l = predict_probs(model, loader, device)
        results[name] = compute_metrics(l, p)
        print(f"[{name}] accuracy {results[name]['accuracy']:.4f}  AUC {results[name]['auc']:.4f}")
    json.dump(results, open("train_metrics.json", "w"), indent=2)
    print(f"Saved best model to {a.model_out}")


if __name__ == "__main__":
    main()
