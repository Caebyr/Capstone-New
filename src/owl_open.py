"""OWLv2 opened up: one image pass gives boxes, normalised class embeddings and the per-patch logit shift and scale, so any
number of text queries (Step 2) or trained heads (Step 3) can be scored without running the image encoder again.

    logit = (class_embed . query + shift) * scale          score = sigmoid(logit)

selfcheck() compares this with the Hugging Face forward pass.
"""
import numpy as np
import torch

OWL, REV = "google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"
CAT_ID = {"small-vehicle": 1, "large-vehicle": 2, "car": 3, "bus": 4, "truck": 5, "building": 6}
MIN_SCORE, MAX_DET = 0.001, 300


class OwlOpen:
    def __init__(self, device="cuda"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.proc = Owlv2Processor.from_pretrained(OWL, revision=REV)
        self.model = Owlv2ForObjectDetection.from_pretrained(OWL, revision=REV).to(device).eval()
        self.device = device

    @torch.no_grad()
    def text(self, prompts):
        t = self.proc(text=list(prompts), return_tensors="pt", padding=True).to(self.device)
        e = self.model.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).float()
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def image(self, img):
        """{'e': [P, 512] unit, 'shift': [P], 'scale': [P], 'box': [P, 4] xyxy pixels (not clipped)}"""
        px = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.device)
        fmap, _ = self.model.image_embedder(px)
        feats = fmap.reshape(1, -1, fmap.shape[-1])
        h = self.model.class_head
        e = h.dense0(feats)[0]
        S = max(img.size)  # boxes are relative to the padded square
        cx, cy, w, hh = self.model.box_predictor(feats, fmap)[0].unbind(-1)
        return {"e": e / (e.norm(dim=-1, keepdim=True) + 1e-6), "shift": h.logit_shift(feats)[0, :, 0],
                "scale": h.elu(h.logit_scale(feats))[0, :, 0] + 1,
                "box": torch.stack([cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2], -1) * S}


def logits(o, q):
    """o from image(); q [K, 512] unit queries -> [P, K]"""
    return (o["e"] @ q.T + o["shift"][:, None]) * o["scale"][:, None]


def to_dets(score, box, classes, image_id, size, nms=None):
    """score [P, K] in [0, 1]. One label per box (highest class), as in run_detectors.py; optional class-wise NMS (IoU)."""
    from torchvision.ops import batched_nms
    s, lab = score.max(-1)
    keep = torch.nonzero(s >= MIN_SCORE)[:, 0]
    W, H = size
    b = box[keep].clone()
    b[:, 0::2] = b[:, 0::2].clamp(0, W); b[:, 1::2] = b[:, 1::2].clamp(0, H)
    s, lab = s[keep], lab[keep]
    ok = (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)
    b, s, lab = b[ok], s[ok], lab[ok]
    if nms is not None and len(s):
        k = batched_nms(b, s, lab, nms)
    else:
        k = torch.argsort(s, descending=True)
    k = k[:MAX_DET]
    b, s, lab = b[k].cpu().numpy(), s[k].cpu().numpy(), lab[k].cpu().numpy()
    return [{"image_id": image_id, "category_id": CAT_ID[classes[int(c)]], "score": round(float(v), 5),
             "bbox": [round(float(x[0]), 1), round(float(x[1]), 1), round(float(x[2] - x[0]), 1), round(float(x[3] - x[1]), 1)]} for x, v, c in zip(b, s, lab)]


def selfcheck(owl, img):
    prompts = ["a photo of a car", "a photo of a building"]
    inp = owl.proc(text=[prompts], images=img, return_tensors="pt").to(owl.device)
    with torch.no_grad():
        out = owl.model(**inp)
        o = owl.image(img)
        lg = logits(o, owl.text(prompts))
    d = float((lg - out.logits[0].float()).abs().max())
    S = max(img.size)
    cx, cy, w, h = out.pred_boxes[0].float().unbind(-1)
    db = float((torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1) * S - o["box"]).abs().max())
    assert d < 1e-2 and db < 1e-2, (d, db)
    return d, db
