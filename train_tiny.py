"""Train TinyCNN on one fold. Checkpoints go to checkpoints/tiny_cnn/, not the ConvNeXt files."""
import copy
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from Models.tiny_cnn import TinyCNN
from data_loader import get_data_v2
from train import evaluate


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def checkpoint_paths(ckpt_dir, cell_line, fold):
    path = os.path.join(ckpt_dir, f"tiny_cnn_{cell_line}_fold{fold}.pt")
    return path, path + ".json"


def run_fold(cell_line, fold, epochs=10, batch_size=64, lr=1e-3, weight_decay=1e-2,
             patience=3, num_workers=0, max_batches=None, data_kwargs=None,
             ckpt_dir="checkpoints/tiny_cnn", seed=0, log_every=100):
    torch.manual_seed(seed)
    device = pick_device()
    print(f"device: {device}")
    data_kwargs = data_kwargs or {}

    train_ds = get_data_v2(cell_line, fold, "train", **data_kwargs)
    val_ds = get_data_v2(cell_line, fold, "val", **data_kwargs)
    test_ds = get_data_v2(cell_line, fold, "test", **data_kwargs)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers)
    test_dl = DataLoader(test_ds, batch_size=batch_size, num_workers=num_workers)

    model = TinyCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyCNN parameters: {n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.PoissonNLLLoss(log_input=False)

    ckpt_path, meta_path = checkpoint_paths(ckpt_dir, cell_line, fold)
    best_val, best_state, bad_epochs = float("inf"), None, 0
    history = []

    for epoch in range(epochs):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_dl):
            if max_batches is not None and step >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            pred = model(x)
            if pred.shape != y.shape:
                raise RuntimeError(f"model output {tuple(pred.shape)} != target {tuple(y.shape)}")
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            running += loss.item()
            seen += 1
            if (step + 1) % log_every == 0:
                print(f"  fold {fold} epoch {epoch} step {step + 1}: train loss {running / log_every:.4f}")
                running = 0.0

        val_loss, val_r = evaluate(model, val_dl, loss_fn, device, max_batches)
        print(f"fold {fold} epoch {epoch}: val loss {val_loss:.4f}  val Pearson {val_r:.4f}  ({time.time() - t0:.0f}s)")
        history.append({
            "epoch": epoch,
            "val_loss": val_loss,
            "val_pearson": val_r,
            "epoch_seconds": time.time() - t0,
            "train_steps": seen,
        })

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(best_state, ckpt_path)
            with open(meta_path, "w") as f:
                json.dump({"best_val_loss": best_val, "next_epoch": epoch + 1, "parameters": n_params}, f)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"fold {fold}: early stop (no val improvement for {patience} epochs)")
                break

    model.load_state_dict(best_state)
    test_loss, test_r = evaluate(model, test_dl, loss_fn, device, max_batches)
    print(f"fold {fold} TEST: loss {test_loss:.4f}  Pearson {test_r:.4f}")
    result = {
        "model": "TinyCNN",
        "parameters": n_params,
        "cell_line": cell_line,
        "fold": fold,
        "best_val_loss": best_val,
        "test_loss": test_loss,
        "test_pearson": test_r,
        "history": history,
    }
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, f"tiny_cnn_{cell_line}_fold{fold}_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    result = run_fold("GM12878", fold=0)
    print(result)
