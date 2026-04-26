
import os, json
import numpy as np, torch
import pathlib
from datetime import datetime
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
from tqdm.auto import tqdm

from .dataset import SeqDataset, pad_collate
from .models import make_model
from .utils import compute_norm_stats, cm_to_fig, bar_plot, scatter_2d

# def train_one(model, loader, opt, device, class_weights=None):
#     ce = torch.nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
#     model.train()
#     losses = []
#     for xb,yb,lengths,mask in loader:
#         xb,yb,lengths = xb.to(device), yb.to(device), lengths.to(device)
#         opt.zero_grad()
#         logits = model(xb, lengths)
#         loss = ce(logits, yb)
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#         opt.step()
#         losses.append(loss.item())
#     return float(np.mean(losses))

# @torch.no_grad()
# def evaluate(model, loader, device):
#     model.eval()
#     preds, trues = [], []
#     for xb,yb,lengths,mask in loader:
#         xb,yb,lengths = xb.to(device), yb.to(device), lengths.to(device)
#         logits = model(xb, lengths)
#         preds.append(logits.argmax(1).cpu().numpy())
#         trues.append(yb.cpu().numpy())
#     y_pred = np.concatenate(preds); y_true = np.concatenate(trues)
#     macro = f1_score(y_true, y_pred, average='macro')
#     cm = confusion_matrix(y_true, y_pred)
#     return macro, cm, y_true, y_pred

def train_one(model, loader, opt, device, class_weights=None, epoch=None, epochs=None, log_interval=50):
    ce = torch.nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    model.train()
    losses = []
    running = 0.0
    pb_desc = f"Train e{epoch+1}/{epochs}" if epoch is not None and epochs is not None else "Train"
    for i, (xb,yb,lengths,mask) in enumerate(tqdm(loader, desc=pb_desc, leave=False)):
        xb,yb,lengths = xb.to(device), yb.to(device), lengths.to(device)
        opt.zero_grad()
        logits = model(xb, lengths)
        loss = ce(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        running += loss.item()
        if (i + 1) % log_interval == 0:
            tqdm.write(f"[{pb_desc}] step {i+1}/{len(loader)} loss={running/log_interval:.4f}")
            running = 0.0
    return float(np.mean(losses))

@torch.no_grad()
def evaluate(model, loader, device, tag="Val"):
    model.eval()
    preds, trues = [], []
    for xb,yb,lengths,mask in tqdm(loader, desc=tag, leave=False):
        xb,yb,lengths = xb.to(device), yb.to(device), lengths.to(device)
        logits = model(xb, lengths)
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(yb.cpu().numpy())
    y_pred = np.concatenate(preds); y_true = np.concatenate(trues)
    macro = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)
    tqdm.write(f"[{tag}] macro-F1={macro:.4f}")
    return macro, cm, y_true, y_pred


def extract_features(model, loader, device):
    # grab penultimate representations (pre-fc). For BaseRNNCls, we replicate forward minus final fc.
    feats, ys = [], []
    model.eval()
    with torch.no_grad():
        for xb,yb,lengths,mask in loader:
            xb,yb,lengths = xb.to(device), yb.to(device), lengths.to(device)
            # replicate internals
            rnn = model.rnn
            packed = torch.nn.utils.rnn.pack_padded_sequence(xb, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = rnn(packed)
            out, _ = torch.nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            idx = (lengths-1).clamp(min=0).unsqueeze(1).unsqueeze(2).expand(-1,1,out.size(2))
            last = out.gather(1, idx).squeeze(1)
            h = model.drop(last)
            feats.append(h.cpu().numpy()); ys.append(yb.cpu().numpy())
    return np.concatenate(feats), np.concatenate(ys)

def main(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    # outdir = cfg.get("outdir", "runs")
    # os.makedirs(outdir, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_name = cfg.get("run_name") or f"{cfg.get('model','model').lower()}_{stamp}"
    outdir_base = cfg.get("outdir", "runs")
    outdir = os.path.join(outdir_base, run_name)
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)


    print(outdir)

    manifest = cfg["manifest_csv"]
    class_map = cfg["class_map_json"]
    file_root = cfg.get("file_root",".")
    in_dim = cfg.get("in_dim", 60)

    import pandas as pd
    df = pd.read_csv(manifest)
    # splits by subject
    val_subj = set(cfg["val_subjects"])
    test_subj = set(cfg["test_subjects"])
    train_df = df[~df['subject'].isin(val_subj | test_subj)]
    val_df   = df[df['subject'].isin(val_subj)]
    test_df  = df[df['subject'].isin(test_subj)]
    # norm stats from train
    stats = compute_norm_stats(train_df['path'].tolist())
    np.savez(os.path.join(outdir,"norm_stats.npz"), mean=stats['mean'], std=stats['std'])

    # datasets/loaders
    # from dataset import SeqDataset, pad_collate
    train_set = SeqDataset(manifest, class_map, file_root, paths=train_df['path'].tolist(), normalize_stats=stats)
    val_set   = SeqDataset(manifest, class_map, file_root, paths=val_df['path'].tolist(),   normalize_stats=stats)
    test_set  = SeqDataset(manifest, class_map, file_root, paths=test_df['path'].tolist(),  normalize_stats=stats)

    bs = cfg.get("batch_size", 64)
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True,  collate_fn=pad_collate)
    val_loader   = DataLoader(val_set,   batch_size=bs, shuffle=False, collate_fn=pad_collate)
    test_loader  = DataLoader(test_set,  batch_size=bs, shuffle=False, collate_fn=pad_collate)

    # model
    nclass = len(json.load(open(class_map)))
    model = make_model(cfg["model"], in_dim=in_dim, hidden=cfg.get("hidden",128),
                       layers=cfg.get("layers",2), dropout=cfg.get("dropout",0.3),
                       nclass=nclass)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr",1e-3), weight_decay=cfg.get("weight_decay",1e-4))

    best, bad, patience = -1.0, 0, cfg.get("patience",10)
    hist = []

    epochs = cfg.get("epochs",100)
    for epoch in tqdm(range(epochs), desc="Epochs"):
        tr_loss = train_one(model, train_loader, opt, device)
        # va_f1, _, _, _ = evaluate(model, val_loader, device) + (None,)  # unpack hack
        va_f1, va_cm, yv, pv = evaluate(model, val_loader, device)
        hist.append({"epoch":epoch, "train_loss":tr_loss, "val_macroF1":va_f1})
        if va_f1 > best:
            best, bad = va_f1, 0
            torch.save(model.state_dict(), os.path.join(outdir, "best.pt"))
            tqdm.write(f"[Checkpoint] epoch={epoch} best_val_macroF1={best:.4f}")
        else:
            bad += 1
        if bad >= patience:
            tqdm.write(f"[EarlyStop] patience={patience} reached at epoch {epoch}")
            break

    # load best and evaluate
    model.load_state_dict(torch.load(os.path.join(outdir, "best.pt"), map_location=device))
    tr_f1, tr_cm, ytr, ptr = evaluate(model, train_loader, device)
    va_f1, va_cm, yv, pv = evaluate(model, val_loader, device)
    te_f1, te_cm, yt, pt = evaluate(model, test_loader, device)

    # reports
    import pandas as pd
    pd.DataFrame(hist).to_csv(os.path.join(outdir, "history.csv"), index=False)
    np.savetxt(os.path.join(outdir, "cm_train.txt"), tr_cm, fmt="%d")
    np.savetxt(os.path.join(outdir, "cm_val.txt"), va_cm, fmt="%d")
    np.savetxt(os.path.join(outdir, "cm_test.txt"), te_cm, fmt="%d")

    # plots
    labels = [k for k,_ in sorted(json.load(open(class_map)).items(), key=lambda kv: kv[1])]
    cm_to_fig(tr_cm, labels, os.path.join(outdir,"cm_train.png"))
    cm_to_fig(va_cm, labels, os.path.join(outdir,"cm_val.png"))
    cm_to_fig(te_cm, labels, os.path.join(outdir,"cm_test.png"))

    # per-class F1 on test
    from sklearn.metrics import f1_score
    # compute per-class f1
    per_class_f1 = f1_score(yt, pt, average=None, labels=range(len(labels)))
    pd.DataFrame({"label":labels, "f1":per_class_f1}).to_csv(os.path.join(outdir,"per_class_f1.csv"), index=False)
    bar_plot(per_class_f1, labels, "Per-class F1 (test)", os.path.join(outdir,"per_class_f1.png"))

    # representation PCA (penultimate)
    feats, ytrue = extract_features(model, test_loader, device)
    X2 = PCA(n_components=2).fit_transform(feats)
    np.savetxt(os.path.join(outdir,"embeddings_2d.csv"), np.column_stack([X2, ytrue]), delimiter=",", fmt="%.5f")
    scatter_2d(X2, ytrue, labels, os.path.join(outdir,"embeddings_2d.png"))

    # summary
    with open(os.path.join(outdir,"summary.json"),"w") as f:
        json.dump({
            "best_val_macroF1": float(best),
            "train_macroF1": float(tr_f1),
            "val_macroF1": float(va_f1),
            "test_macroF1": float(te_f1),
            "model": cfg["model"],
            "hidden": cfg.get("hidden",128),
            "layers": cfg.get("layers",2),
            "dropout": cfg.get("dropout",0.3),
        }, f, indent=2)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    main(args.config)
