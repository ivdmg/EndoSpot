"""Explain the small-bowel -> colon boundary with the model's own numbers.

Two panels:
  * frames at 8 fps across the predicted transition (so the reader sees exactly
    what the capsule saw — bile, foam, LED reflections);
  * the model's scores over the last ~3 minutes at 2 fps: probability of the
    ileocaecal-valve class, the scene-change term and their product.

Honest caveat that the figure states as well: this study has no annotated
ileocaecal valve (`datasets/organ/dataset.json` has `icv: null`), so the
boundary is an estimate, not a verified hit.

Run from project root:  .venv/bin/python ml/demo/make_icv_figure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "ml" / "organ"))
from boundaries import smooth, change_score  # noqa: E402
from dataset import build_model, device, get_transforms  # noqa: E402

WINDOW = Path("/Users/ivan/.hermes/cache/scratch/icv_window")   # 8 fps, 1684..1696
FULL = Path("/Users/ivan/.hermes/cache/scratch/full_full")      # 2 fps, whole study
OUT = PROJECT / "reports" / "transitions"
WEIGHTS = PROJECT / "models" / "organ" / "best.pt"
T_FULL0, FULL_FPS = 0.0, 2.0
T_W0, W_FPS = 1684.0, 8.0


def infer(model, tf, dev, paths, batch=32):
    feats, probs = [], []
    handle = model.fc.register_forward_hook(
        lambda mod, inp, out: feats.append(inp[0].detach().float().cpu()))
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(dev)
            probs.extend(model(x).softmax(1).cpu().numpy())
    handle.remove()
    return np.array(probs), torch.cat(feats).numpy().reshape(len(paths), -1)


def main():
    ckpt = torch.load(WEIGHTS, map_location="cpu")
    model = build_model(ckpt["arch"], num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    dev = device()
    model.to(dev).eval()
    tf = get_transforms(False, ckpt.get("size", 224))
    icv = ckpt["classes"].index("ileocecal_valve")

    # --- last 3 minutes at 2 fps -----------------------------------------
    full = sorted(FULL.glob("*.jpg"))
    start = int((1742.5 - 130) * FULL_FPS)
    wide = full[start:]
    t_wide = np.array([(start + i + 0.5) / FULL_FPS for i in range(len(wide))])
    pw, fw = infer(model, tf, dev, wide)
    p_wide = smooth(pw[:, icv], k=7)
    c_wide = change_score(fw, w=8)
    s_wide = p_wide * (1 + 0.2 * c_wide)
    k_wide = int(np.argmax(s_wide))

    # --- 12 s at 8 fps around the boundary --------------------------------
    win = sorted(WINDOW.glob("f*.jpg"))
    t_win = np.array([T_W0 + (i + 0.5) / W_FPS for i in range(len(win))])
    pv, fv = infer(model, tf, dev, win)
    p_win = smooth(pv[:, icv], k=7)
    c_win = change_score(fv, w=8)
    s_win = p_win * (1 + 0.2 * c_win)
    k_win = int(np.argmax(s_win))

    # --- figure -----------------------------------------------------------
    fig = plt.figure(figsize=(14.5, 9.2), dpi=130)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.3], hspace=0.24)
    fig.patch.set_facecolor("#121214")

    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    ax0.set_facecolor("#121214")
    picks = [int(np.argmin(np.abs(t_win - t))) for t in np.arange(1686.0, 1691.6, 0.5)]
    n = len(picks)
    for j, idx in enumerate(picks):
        im = np.asarray(Image.open(win[idx]).convert("RGB"))
        box = ax0.inset_axes([j / n, 0.26, 0.97 / n, 0.66])
        box.imshow(im)
        box.set_xticks([]); box.set_yticks([])
        edge = "#c49a4a" if t_win[idx] < t_win[k_win] else "#6fb383"
        for sp in box.spines.values():
            sp.set_color(edge); sp.set_linewidth(2.0)
        ax0.text((j + 0.5) / n, 0.13, f"{t_win[idx]:.1f} с", ha="center",
                 fontsize=10, color="#dddddd", transform=ax0.transAxes)
    ax0.text(0, 1.0, "Что видит капсула: мутная жёлчь, пена, блики светодиодов — «красивого» клапана нет",
             fontsize=13, color="#eeeeee", transform=ax0.transAxes)

    ax = fig.add_subplot(gs[1])
    ax.set_facecolor("#16161a")
    ax.plot(t_wide, p_wide, color="#c49a4a", lw=1.7, label="вероятность «илеоцекальный клапан»")
    ax.plot(t_wide, c_wide, color="#7aa3c4", lw=1.4, label="смена сцены (0..1)")
    ax.plot(t_wide, s_wide, color="#e8e8ea", lw=2.0,
            label="итог = вероятность × (1 + 0,2 × сцена)")
    ax.axvline(t_wide[k_wide], color="#6fb383", ls="--", lw=1.6)
    ax.annotate(f"пик итога: {t_wide[k_wide]:.1f} с", xy=(t_wide[k_wide], s_wide[k_wide]),
                xytext=(t_wide[k_wide] - 42, min(1.0, s_wide[k_wide] + 0.12)),
                color="#6fb383", fontsize=11,
                arrowprops=dict(arrowstyle="->", color="#6fb383", lw=1.2))
    ax.axvspan(1690, 1691.5, color="#6fb383", alpha=0.10)
    ax.set_xlabel("время, с", color="#cccccc")
    ax.set_ylabel("значение", color="#cccccc")
    ax.set_ylim(0, 1.15)
    ax.tick_params(colors="#aaaaaa")
    for sp in ax.spines.values():
        sp.set_color("#333333")
    ax.grid(alpha=0.15, color="#888888")
    ax.legend(facecolor="#16161a", edgecolor="#333333", labelcolor="#dddddd",
              fontsize=10, loc="lower left")
    ax.set_title("Последние 2 минуты записи: модель «уверена», что клапан рядом, "
                 "но не может указать секунду — кривая плоская",
                 color="#cccccc", fontsize=12, loc="left")

    path = OUT / "icv_boundary.png"
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    print("wrote", path)
    print(f"2 fps pick: {t_wide[k_wide]:.1f}s  p={p_wide[k_wide]:.3f}  scene={c_wide[k_wide]:.3f}")
    print(f"8 fps pick: {t_win[k_win]:.1f}s  p={p_win[k_win]:.3f}  scene={c_win[k_win]:.3f}")
    print(f"wide: p range {p_wide.min():.2f}..{p_wide.max():.2f}, "
          f"scene range {c_wide.min():.2f}..{c_wide.max():.2f}")


if __name__ == "__main__":
    main()
