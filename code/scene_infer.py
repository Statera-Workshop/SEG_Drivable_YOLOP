"""scene_infer.py - Phase 5 scene understanding with public weights (registry S04-S06), first-pass check (S-infer).

    python p5/scene_infer.py --model maskformer      # maskformer yolop hybridnets
KITTI-STEP validation sequences, every 10th frame (at most 250 frames), full resolution; no training on KITTI.
maskformer            mIoU over the KITTI-STEP classes that have a COCO counterpart (names mapped, table COCO2STEP).
                      Reference: every pixel gets the most frequent class.
yolop, hybridnets     IoU of the predicted drivable area with the KITTI-STEP class road. Drivable area (BDD100K) leaves
                      out opposite lanes that count as road here, so the IoU has a ceiling below 1. Reference: the lower
                      half of the image.
Pass: above the reference, and the same output on a second run.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import ROOT, finish, make_run, seed  # noqa: E402

STEP = Path(os.environ.get("P5_KSTEP", ROOT / "data" / "kitti-step"))             # panoptic_maps/val/<seq>/<frame>.png
IMG = Path(os.environ.get("P3_KMOTS", ROOT / "data" / "KITTI_MOTS")) / "training" / "image_02"
VAL = ["0002", "0006", "0007", "0008", "0010", "0013", "0014", "0016", "0018"]
CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
           "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
COCO2STEP = {"road": "road", "pavement": "sidewalk", "platform": "sidewalk", "building": "building", "house": "building",
             "wall": "wall", "fence": "fence", "traffic light": "traffic light", "stop sign": "traffic sign",
             "tree": "vegetation", "flower": "vegetation", "grass": "terrain", "dirt": "terrain", "gravel": "terrain",
             "sand": "terrain", "sky": "sky", "person": "person", "car": "car", "truck": "truck", "bus": "bus",
             "train": "train", "motorcycle": "motorcycle", "bicycle": "bicycle"}
NOTES = {
    "maskformer": "MaskFormer (Cheng et al. 2021), facebook/maskformer-swin-tiny-coco through transformers (weights "
                  "CC BY-NC 4.0), semantic map from the panoptic model",
    "yolop": "YOLOP (Wu et al. 2022), official repository and End-to-end.pth (MIT), drivable-area head only, 640 px",
    "hybridnets": "HybridNets (Vu et al. 2022), official repository and hybridnets.pth (MIT), road head only, 640 px",
}


def frames(cap):
    dirs = {d.name: d for d in sorted(STEP.rglob("0*")) if d.is_dir() and d.name in VAL and any(d.glob("*.png"))
            and "image" not in str(d.relative_to(STEP))}
    fs = [(IMG / q / f.name, f) for q, d in sorted(dirs.items()) for f in sorted(d.glob("*.png"))[::10]]
    fs = [x for x in fs if x[0].exists()]
    for k in np.sort(np.random.default_rng(777).permutation(len(fs))[:cap]):
        gt = np.asarray(Image.open(fs[k][1]))
        gt = gt[..., 0] if gt.ndim == 3 else gt                                   # red channel = class, 255 = void
        yield np.asarray(Image.open(fs[k][0]).convert("RGB")), gt


def ext(repo):
    d = Path(os.environ.get("P5_EXT", ROOT / "ext")) / repo.split("/")[1]
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}", str(d)], check=True)
    sys.path.insert(0, str(d))
    return d


def loader(m, dev):
    """Returns f(image) -> class map (maskformer: index into CLASSES or 255; others: 1 = drivable)."""
    import torch
    import torch.nn.functional as F
    if m == "maskformer":
        from transformers import AutoImageProcessor, MaskFormerConfig, MaskFormerForInstanceSegmentation
        name = "facebook/maskformer-swin-tiny-coco"
        if os.environ.get("P5_NO_WEIGHTS") == "1":                                # code test without a network
            from transformers import MaskFormerImageProcessor
            proc, net = MaskFormerImageProcessor(), MaskFormerForInstanceSegmentation(MaskFormerConfig(num_labels=5))
            net.config.id2label = dict(enumerate(["road", "car", "tree-merged", "sky-other-merged", "banana"]))
        else:
            proc, net = AutoImageProcessor.from_pretrained(name), MaskFormerForInstanceSegmentation.from_pretrained(name)
        net = net.to(dev).eval()
        lut = np.full(max(net.config.id2label) + 1, 255, np.uint8)
        for i, n in net.config.id2label.items():
            n = n.lower().replace("-other", "").replace("-merged", "").replace("-stuff", "").strip()
            if n in COCO2STEP:
                lut[int(i)] = CLASSES.index(COCO2STEP[n])
        f_known = int((lut != 255).sum())
        print(f"maskformer: {f_known} COCO classes mapped")

        @torch.no_grad()
        def f(im):
            o = net(**proc(images=im, return_tensors="pt").to(dev))
            s = proc.post_process_semantic_segmentation(o, target_sizes=[im.shape[:2]])[0]
            return lut[s.cpu().numpy()]
        return f
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    if m == "yolop":
        d = ext("hustvl/YOLOP")
        from lib.config import cfg
        from lib.models import get_net
        net = get_net(cfg)
        net.load_state_dict(torch.load(d / "weights" / "End-to-end.pth", map_location="cpu", weights_only=False)["state_dict"])
        head = lambda o: o[1]
    else:
        ext("datvuthanh/HybridNets")
        import types
        for n in ("efficientnet", "resnest", "res2net", "regnet", "sknet", "mobilenetv3", "gernet"):
            x = types.ModuleType(f"encoders.timm_{n}")                            # unused encoders written for an old timm
            setattr(x, f"timm_{n}_encoders", {})
            sys.modules[f"encoders.timm_{n}"] = x
        from backbone import HybridNetsBackbone
        w = Path(os.environ.get("P5_EXT", ROOT / "ext")) / "hyb" / "hybridnets.pth"
        if not w.exists():
            w.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                "https://github.com/datvuthanh/HybridNets/releases/download/v1.0/hybridnets.pth", str(w), progress=False)
        net = HybridNetsBackbone(compound_coef=3, num_classes=1, ratios=[(0.62, 1.58), (1.0, 1.0), (1.58, 0.62)],
                                 scales=[2 ** 0, 2 ** 0.70, 2 ** 1.32], seg_classes=2, backbone_name=None,
                                 seg_mode="multiclass")
        net.load_state_dict(torch.load(w, map_location="cpu", weights_only=False))
        head = lambda o: o[4]
    net = net.to(dev).eval()

    @torch.no_grad()
    def f(im):
        H, W = im.shape[:2]
        h, w = int(round(H * 640 / W)), 640
        x = torch.from_numpy(im.copy()).to(dev).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, (h, w), mode="bilinear", antialias=True)
        H2 = int(np.ceil(h / 128) * 128)
        t = (H2 - h) // 2
        x = F.pad((x - mean) / std, (0, 0, t, H2 - h - t), value=0.0)             # letterbox, grey border
        s = head(net(x))[:, :, t:t + h]
        return (F.interpolate(s.float(), (H, W), mode="bilinear").argmax(1)[0] == 1).cpu().numpy().astype(np.uint8)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed()
    run = make_run(f"scene_{a.model}", "SCENE", "S-infer", a.max_min)
    import torch
    f = loader(a.model, "cuda" if torch.cuda.is_available() else "cpu")
    C = np.zeros((19, 20), np.int64)                                              # confusion, column 19 = other
    I = U = Ih = Uh = P = G = 0
    same, n = 1.0, 0
    for im, gt in frames(a.n):
        p = f(im)
        if n < 5:
            same = min(same, float((p == f(im)).mean()))
        ok = gt < 19
        if a.model == "maskformer":
            C += np.bincount(gt[ok].astype(int) * 20 + np.minimum(p[ok], 19), minlength=380).reshape(19, 20)
        else:
            g, q, h = (gt == 0) & ok, (p == 1) & ok, ok.copy()
            h[:h.shape[0] // 2] = False
            I, U, P, G = I + (g & q).sum(), U + (g | q).sum(), P + q.sum(), G + g.sum()
            Ih, Uh = Ih + (g & h).sum(), Uh + (g | h).sum()
        n += 1
        if n % 10 == 0:
            run.log(n, frames=n)
    if not n:
        finish(run, "blocked", "data: no KITTI-STEP validation frames found", notes=NOTES[a.model])
        print("no frames")
        return
    if a.model == "maskformer":
        use = [i for i in range(19) if C[i].sum() and CLASSES[i] in COCO2STEP.values()]
        iou = {CLASSES[i]: C[i, i] / max(C[i].sum() + C[:, i].sum() - C[i, i], 1) for i in use}
        top = int(C.sum(1).argmax())
        v, r = float(np.mean(list(iou.values()))), C[top].sum() / C.sum() / len(use)
        met = f"mIoU ({len(use)} classes)"
        extra = "IoU " + ", ".join(f"{k} {x:.2f}" for k, x in iou.items())
    else:
        v, r, met = I / max(U, 1), Ih / Uh, "drivable area IoU with road"
        extra = f"precision {I / max(P, 1):.3f}, recall {I / max(G, 1):.3f}"
    ok = v > r and same > 0.999
    finish(run, "pass" if ok else "fail", "above the reference, repeatable" if ok else
           ("not above the reference" if v <= r else "output differs between two runs"),
           met, round(float(v), 4), round(float(r), 4), f"{NOTES[a.model]}; {n} frames; {extra}; repeat agreement {same:.5f}")
    print(f"scene_{a.model}: {'pass' if ok else 'fail'} {met} {v:.4f} (reference {r:.4f}) | {n} frames | {extra}")


if __name__ == "__main__":
    main()
