"""
Grad-CAM for the trained ParallelCSWinKANTransformer on the TEST set.

Run from the repository folder.  pip install grad-cam opencv-python-headless

STEP 1 - make candidates: 10 correctly classified images per class (random, fixed seed)
    python3 gradcam_test.py
    -> results/gradcam/candidates/sheet_<class>.png    look at these and pick ONE number per class
    -> results/gradcam/candidates/<class>/NN_orig.png and NN_cam.png

STEP 2 - build the final figure from the chosen candidates (no model needed, takes a second)
    python3 gradcam_test.py --compose 3,1,7,2,5,4,9,6,8,10
    10 numbers, one per class, in this order:
    astrocytoma, ependymoma, germinoma, glioblastoma, medulloblastoma,
    meningioma, no_tumor, oligodendroglioma, pituitary, schwannoma
    -> results/gradcam/gradcam_correct.png / .pdf

Only some classes / more candidates (e.g. 30 each for two classes):
    python3 gradcam_test.py --classes medulloblastoma,pituitary --per-class 30 --seed 7 \
        --out-dir ./results/gradcam_extra
    (sheets are split in pages of 10: sheet_<class>_1.png, _2.png, _3.png)

Options:  --seed N (another random set)   --per-class N   --classes a,b   --errors (also make the
misclassified-images figure, all classes only)   --layer stage3.5 (sharper maps)   --list-layers
"""

import os
import json
import math
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from parallel_cswin_kan_classes import ParallelCSWinKANTransformer

# ---------------- Defaults (same as train / evaluate scripts) ----------------
DEFAULT_DATA_DIR = os.environ.get("DATA_DIR", "./dataset")   # export DATA_DIR=/path/to/dataset
DEFAULT_CKPT = "./checkpoints_parallel_kan/best_kan.pth"
DEFAULT_OUT = "./results/gradcam"
CLASS_NAMES = ["astrocytoma", "ependymoma", "germinoma", "glioblastoma", "medulloblastoma",
               "meningioma", "no_tumor", "oligodendroglioma", "pituitary", "schwannoma"]
NUM_CLASSES = 10
IMG_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RED = "#A52A2A"


# ---------------- Helpers ----------------
def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM on the test set")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--split", default="test", help="sub-folder of data-dir (default: test)")
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--layer", default=None,
                   help="target layer name (default: stage4.1 = last block; try stage3.5 for sharper maps)")
    p.add_argument("--list-layers", action="store_true", help="print module names and exit")
    p.add_argument("--method", choices=["gradcam", "gradcampp"], default="gradcam")
    p.add_argument("--per-class", type=int, default=10, help="candidate images per class (default 10)")
    p.add_argument("--classes", default=None,
                   help="only these classes, comma-separated, e.g. medulloblastoma,pituitary (default: all)")
    p.add_argument("--compose", default=None,
                   help="10 comma-separated candidate numbers (one per class, in class order) -> final figure")
    p.add_argument("--errors", action="store_true", help="also make the misclassified-images figure")
    p.add_argument("--cols", type=int, default=5, help="columns in the figure grids")
    p.add_argument("--image-weight", type=float, default=0.5,
                   help="weight of the original image in the overlay (0-1)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def pretty(name):
    return name.replace("_", " ").capitalize()


def load_model(ckpt_path):
    model = ParallelCSWinKANTransformer(
        img_size=IMG_SIZE, in_chans=3, num_classes=NUM_CLASSES,
        embed_dim=64, depth=[2, 2, 6, 2], split_size=[1, 2, 8, 8],
        num_heads=[2, 4, 8, 16], kan_groups=4,
    )
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def find_target_layer(model, name):
    """Return (name, module). Default = the LAST block of stage 4 (model.stage4[-1]):
    output (B, 256, 512) tokens = a 16x16 map. Use --layer stage3.5 for a 32x32 map."""
    mods = dict(model.named_modules())
    if name:
        if name not in mods:
            raise SystemExit(f"Layer '{name}' not found. Run with --list-layers.")
        return name, mods[name]
    if hasattr(model, "stage4") and len(model.stage4) > 0:
        return f"stage4.{len(model.stage4) - 1}", model.stage4[-1]
    matches = [n for n, m in model.named_modules() if n and "block" in type(m).__name__.lower()]
    if not matches:
        raise SystemExit("No block-like module found. Run --list-layers and pass --layer NAME.")
    return matches[-1], mods[matches[-1]]


def reshape_transform(t):
    """Make the hooked output (B, C, H, W) for Grad-CAM."""
    if t.dim() == 3:                                  # (B, N, C) tokens
        b, n, c = t.shape
        h = w = int(round(n ** 0.5))
        if h * w != n:
            raise RuntimeError(f"{n} tokens is not a square map; pick another layer with --layer")
        return t.reshape(b, h, w, c).permute(0, 3, 1, 2)
    if t.dim() == 4 and t.shape[-1] > t.shape[1]:     # (B, H, W, C) channels-last
        return t.permute(0, 3, 1, 2)
    return t                                          # already (B, C, H, W)


@torch.no_grad()
def predict_all(model, loader):
    preds = []
    for i, (imgs, _) in enumerate(loader):
        out = model(imgs.to(DEVICE))
        preds.extend(out.argmax(1).cpu().tolist())
        if (i + 1) % 25 == 0:
            print(f"  predicted {i + 1}/{len(loader)} batches", flush=True)
    return np.array(preds)


def make_grid(items, cols, path_base, header_fn, size=3.0, save_pdf=True):
    """items: dicts with 'orig' and 'cam' (HxWx3). Two rows (orig, cam) per group of `cols` items."""
    n = len(items)
    groups = math.ceil(n / cols)
    fig, axes = plt.subplots(groups * 2, cols, figsize=(size * cols, (2 * size + 0.5) * groups),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, it in enumerate(items):
        g, c = divmod(k, cols)
        a_top, a_bot = axes[2 * g, c], axes[2 * g + 1, c]
        a_top.imshow(it["orig"])
        a_top.set_title(header_fn(it), fontsize=12, fontweight="bold", color=RED)
        a_bot.imshow(it["cam"])
        a_bot.set_title("Grad-CAM", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path_base + ".png", dpi=300, bbox_inches="tight")
    if save_pdf:
        plt.savefig(path_base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path_base}.png" + (" / .pdf" if save_pdf else ""))


def compose(args):
    """STEP 2: build the final figure from the saved candidate images (no model needed)."""
    try:
        picks = [int(x) for x in args.compose.split(",")]
    except ValueError:
        raise SystemExit("--compose needs numbers separated by commas, e.g. 3,1,7,2,5,4,9,6,8,10")
    if len(picks) != NUM_CLASSES:
        raise SystemExit(f"--compose needs exactly {NUM_CLASSES} numbers (one per class), got {len(picks)}.\n"
                         f"Order: {', '.join(CLASS_NAMES)}")
    cdir = os.path.join(args.out_dir, "candidates")
    items = []
    for cname, k in zip(CLASS_NAMES, picks):
        po = os.path.join(cdir, cname, f"{k:02d}_orig.png")
        pc = os.path.join(cdir, cname, f"{k:02d}_cam.png")
        if not (os.path.exists(po) and os.path.exists(pc)):
            raise SystemExit(f"Candidate #{k} for {cname} not found in {cdir}/{cname}. Run step 1 first.")
        items.append({"name": pretty(cname), "orig": plt.imread(po), "cam": plt.imread(pc)})
        print(f"  {cname:18s} -> candidate #{k}")
    make_grid(items, args.cols, os.path.join(args.out_dir, "gradcam_correct"),
              header_fn=lambda it: it["name"])


# ---------------- Main ----------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.compose:                      # step 2 - no model needed
        compose(args)
        return

    cdir = os.path.join(args.out_dir, "candidates")
    os.makedirs(os.path.join(args.out_dir, "individual"), exist_ok=True)

    model = load_model(args.checkpoint)

    if args.list_layers:
        for n, m in model.named_modules():
            if n:
                print(f"{n:60s} {type(m).__name__}")
        return

    # two views of the same images: normalized for the model, raw for the overlay
    model_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    raw_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    root = os.path.join(args.data_dir, args.split)
    ds = datasets.ImageFolder(root, transform=model_tf)
    ds_raw = datasets.ImageFolder(root, transform=raw_tf)
    classes = ds.classes
    assert len(classes) == NUM_CLASSES, f"Expected {NUM_CLASSES} classes, found {classes}"
    labels = np.array([y for _, y in ds.samples])
    print(f"{args.split} set: {len(ds)} images, classes: {classes}")

    if args.classes:
        wanted = [c.strip() for c in args.classes.split(",") if c.strip()]
        bad = [c for c in wanted if c not in classes]
        if bad:
            raise SystemExit(f"Unknown class(es) {bad}. Available: {classes}")
        sel = [classes.index(c) for c in wanted]
        print(f"Only these classes: {wanted}")
    else:
        sel = list(range(NUM_CLASSES))

    # target layer
    layer_name, layer = find_target_layer(model, args.layer)
    shape_box = {}

    def _grab_shape(module, inputs, output):      # must return None, or it replaces the output
        shape_box["shape"] = tuple(output.shape) if torch.is_tensor(output) else type(output).__name__

    hook = layer.register_forward_hook(_grab_shape)
    with torch.no_grad():
        model(ds[0][0].unsqueeze(0).to(DEVICE))
    hook.remove()
    print(f"\nTarget layer: {layer_name} ({type(layer).__name__}), raw output shape: {shape_box['shape']}")
    if not isinstance(shape_box["shape"], tuple):
        raise SystemExit("This layer does not return a single tensor. Choose another with --layer.")
    chk = reshape_transform(torch.zeros(shape_box["shape"]))
    print(f"After reshape (B, C, H, W): {tuple(chk.shape)}\n")

    # predictions for the whole split, to know which images are right / wrong
    print("Predicting ...")
    eval_idx = np.where(np.isin(labels, sel))[0]
    loader = DataLoader(Subset(ds, eval_idx.tolist()), batch_size=8, shuffle=False,
                        num_workers=2, pin_memory=True)
    preds = np.full(len(ds), -1, dtype=int)
    preds[eval_idx] = predict_all(model, loader)
    acc = (preds[eval_idx] == labels[eval_idx]).mean()
    print(f"Accuracy on the {len(eval_idx)} evaluated '{args.split}' images: {acc * 100:.2f}%  "
          f"|  errors: {(preds[eval_idx] != labels[eval_idx]).sum()}\n")

    # Grad-CAM object (float32, no autocast)
    cam_cls = GradCAM if args.method == "gradcam" else GradCAMPlusPlus
    try:
        cam = cam_cls(model=model, target_layers=[layer], reshape_transform=reshape_transform)
    except TypeError:                                   # very old grad-cam versions
        cam = cam_cls(model=model, target_layers=[layer], reshape_transform=reshape_transform,
                      use_cuda=(DEVICE == "cuda"))

    def explain(idx, target_class):
        x = ds[idx][0].unsqueeze(0).to(DEVICE)
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(target_class))])[0]
        rgb = ds_raw[idx][0].permute(1, 2, 0).numpy().astype(np.float32)
        overlay = show_cam_on_image(rgb, g, use_rgb=True, image_weight=args.image_weight)
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return rgb, overlay

    rng = np.random.default_rng(args.seed)
    index = {"seed": args.seed, "method": args.method, "layer": layer_name,
             "checkpoint": args.checkpoint, "candidates": {}, "errors": []}

    # ---- STEP 1: candidates = N correctly classified images per class, picked at random ----
    for c, cname in enumerate(classes):
        if c not in sel:
            continue
        os.makedirs(os.path.join(cdir, cname), exist_ok=True)
        pool = np.where((labels == c) & (preds == c))[0]
        pick = rng.choice(pool, size=min(args.per_class, len(pool)), replace=False)
        items = []
        index["candidates"][cname] = []
        for k, idx in enumerate(pick, start=1):
            rgb, ov = explain(int(idx), c)
            plt.imsave(os.path.join(cdir, cname, f"{k:02d}_orig.png"), rgb)
            plt.imsave(os.path.join(cdir, cname, f"{k:02d}_cam.png"), ov)
            path = ds.samples[int(idx)][0]
            index["candidates"][cname].append({"number": k, "path": path})
            items.append({"k": k, "orig": rgb, "cam": ov})
        if len(items) <= 10:
            make_grid(items, 5, os.path.join(cdir, f"sheet_{cname}"),
                      header_fn=lambda it: f"#{it['k']}", save_pdf=False)
        else:                                   # pages of 10 candidates
            for p0 in range(0, len(items), 10):
                make_grid(items[p0:p0 + 10], 5, os.path.join(cdir, f"sheet_{cname}_{p0 // 10 + 1}"),
                          header_fn=lambda it: f"#{it['k']}", save_pdf=False)
        print(f"  {cname:18s} {len(items)} candidates")

    # ---- optional: all misclassified images (Grad-CAM for the PREDICTED class) ----
    if args.errors and args.classes:
        print("--errors is only available when all classes are processed; skipped.")
    elif args.errors:
        err_idx = np.where(preds != labels)[0]
        error_items = []
        for idx in err_idx:
            t, p = int(labels[idx]), int(preds[idx])
            rgb, ov = explain(int(idx), p)
            path = ds.samples[int(idx)][0]
            error_items.append({"true": pretty(classes[t]), "pred": pretty(classes[p]), "orig": rgb, "cam": ov})
            plt.imsave(os.path.join(args.out_dir, "individual",
                                    f"error_{classes[t]}_as_{classes[p]}_{idx}.png"), ov)
            index["errors"].append({"true": classes[t], "pred": classes[p], "path": path})
        if error_items:
            make_grid(error_items, 4, os.path.join(args.out_dir, "gradcam_errors"),
                      header_fn=lambda it: f"True: {it['true']}\nPred: {it['pred']}")

    with open(os.path.join(args.out_dir, "gradcam_candidates_index.json"), "w") as f:
        json.dump(index, f, indent=2)

    print(f"\nDone. Look at the sheet_*.png files in {cdir}")
    if not args.classes:
        print("Choose one number per class, then run:")
        print("  python3 gradcam_test.py --compose n1,n2,n3,n4,n5,n6,n7,n8,n9,n10")
        print("  (order: " + ", ".join(CLASS_NAMES) + ")")


if __name__ == "__main__":
    main()
