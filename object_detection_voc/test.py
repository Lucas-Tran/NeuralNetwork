import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, batched_nms
from general import IMG_SIZE, GRID_SIZE, anchor_boxes
from YOLO_Dataset import YOLO_Dataset
from YOLOv8GridDetector import YOLOv8GridDetector

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
    "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv monitor"
]

def compute_ap(recalls, precisions):
    """Computes VOC-style Average Precision (area under precision-recall curve)."""
    mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
    for i in range(mpre.size(0) - 1, 0, -1):
        mpre[i - 1] = torch.maximum(mpre[i - 1], mpre[i])
    idx = torch.where(mrec[1:] != mrec[:-1])[0]
    return torch.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).item()

def compute_map(all_preds, all_gts, iou_thresh=0.5):
    """Computes mAP@iou_thresh across all 20 classes using pure PyTorch."""
    aps = []
    for c in range(20):
        c_preds = []  # (score, img_idx, box)
        c_gts = {}    # img_idx -> {"boxes": Tensor, "matched": BoolTensor}
        total_gts = 0

        for img_idx, (pred, gt) in enumerate(zip(all_preds, all_gts)):
            p_mask = pred["labels"] == c
            for box, score in zip(pred["boxes"][p_mask], pred["scores"][p_mask]):
                c_preds.append((score.item(), img_idx, box))

            g_mask = gt["labels"] == c
            g_boxes = gt["boxes"][g_mask]
            c_gts[img_idx] = {
                "boxes": g_boxes,
                "matched": torch.zeros(g_boxes.size(0), dtype=torch.bool)
            }
            total_gts += g_boxes.size(0)

        if total_gts == 0 or len(c_preds) == 0:
            aps.append(0.0)
            continue

        c_preds.sort(key=lambda x: x[0], reverse=True)
        tp = torch.zeros(len(c_preds))
        fp = torch.zeros(len(c_preds))

        for i, (_, img_idx, p_box) in enumerate(c_preds):
            gt_info = c_gts[img_idx]
            if gt_info["boxes"].numel() == 0:
                fp[i] = 1.0
                continue

            ious = box_iou(p_box.unsqueeze(0), gt_info["boxes"]).squeeze(0)
            max_iou, max_idx = ious.max(dim=0)

            if max_iou >= iou_thresh and not gt_info["matched"][max_idx]:
                tp[i] = 1.0
                gt_info["matched"][max_idx] = True
            else:
                fp[i] = 1.0

        cum_tp = torch.cumsum(tp, dim=0)
        cum_fp = torch.cumsum(fp, dim=0)
        recalls = cum_tp / total_gts
        precisions = cum_tp / (cum_tp + cum_fp + 1e-8)
        aps.append(compute_ap(recalls, precisions))

    return sum(aps) / len(aps), aps

@torch.no_grad()
def evaluate_split(model, dataset, device, batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    num_anchors = anchor_boxes.size(0)

    total_gt = 0
    correct_cls = 0
    class_correct = torch.zeros(20)
    class_total = torch.zeros(20)

    all_ious = []
    pos_obj_probs = []
    neg_obj_probs = []
    all_preds, all_gts = [], []

    for images, Y in loader:
        images, Y = images.to(device), Y.to(device)
        B = images.size(0)
        output = model(images)  # (B, A * 25, G, G)

        batch_pred_boxes = []
        batch_pred_scores = []
        batch_pred_labels = []
        batch_gt_boxes = []
        batch_gt_labels = []

        for a in range(num_anchors):
            out_a = output[:, a * 25 : (a + 1) * 25]  # (B, 25, G, G)
            Y_a = Y[:, a * 6 : (a + 1) * 6]           # (B, 6, G, G)

            obj_mask = Y_a[:, 0] == 1.0
            neg_mask = ~obj_mask

            # 1. Objectness Calibration
            obj_probs = torch.sigmoid(out_a[:, 0])
            pos_obj_probs.append(obj_probs[obj_mask])
            neg_obj_probs.append(obj_probs[neg_mask])

            # 2. Oracle Classification Accuracy (on positive anchor cells)
            pred_cls = out_a[:, 1:21].argmax(dim=1)
            gt_cls = Y_a[:, 1].long()

            pos_preds = pred_cls[obj_mask].cpu()
            pos_gts = gt_cls[obj_mask].cpu()
            correct_cls += (pos_preds == pos_gts).sum().item()
            total_gt += pos_gts.numel()

            for c in range(20):
                c_mask = pos_gts == c
                class_total[c] += c_mask.sum().item()
                class_correct[c] += (pos_preds[c_mask] == c).sum().item()

            # 3. Oracle Box Localization IoU (on positive anchor cells)
            anchor_wh = (anchor_boxes[:, 2:4] - anchor_boxes[:, 0:2]).view(1, -1, 2, 1, 1).to(device)
            decoded_norm = out_a[:, 21:25].clamp(0.0, 1.0)

            pred_boxes = decoded_norm.permute(0, 2, 3, 1)[obj_mask]
            gt_boxes = Y_a[:, 2:6].permute(0, 2, 3, 1)[obj_mask]
            if pred_boxes.numel() > 0:
                all_ious.append(torch.diag(box_iou(pred_boxes, gt_boxes)))

            # 4. Collect candidate predictions & GTs across all anchors
            decoded_px = decoded_norm.permute(0, 2, 3, 1) * IMG_SIZE  # (B, G, G, 4)
            cls_probs, cls_ids = torch.softmax(out_a[:, 1:21], dim=1).max(dim=1)
            scores = obj_probs * cls_probs

            batch_pred_boxes.append(decoded_px.reshape(B, -1, 4))
            batch_pred_scores.append(scores.reshape(B, -1))
            batch_pred_labels.append(cls_ids.reshape(B, -1))

            batch_gt_boxes.append((Y_a[:, 2:6].permute(0, 2, 3, 1) * IMG_SIZE).reshape(B, -1, 4))
            batch_gt_labels.append(Y_a[:, 1].long().reshape(B, -1))
            if a == 0:
                batch_gt_masks = [obj_mask.reshape(B, -1)]
            else:
                batch_gt_masks.append(obj_mask.reshape(B, -1))

        # Concatenate across all 3 anchors -> (B, A * G * G, ...)
        all_b_boxes = torch.cat(batch_pred_boxes, dim=1)
        all_b_scores = torch.cat(batch_pred_scores, dim=1)
        all_b_labels = torch.cat(batch_pred_labels, dim=1)

        all_g_boxes = torch.cat(batch_gt_boxes, dim=1)
        all_g_labels = torch.cat(batch_gt_labels, dim=1)
        all_g_masks = torch.cat(batch_gt_masks, dim=1)

        for b in range(B):
            keep_conf = all_b_scores[b] > 0.05
            b_boxes = all_b_boxes[b][keep_conf]
            b_scores = all_b_scores[b][keep_conf]
            b_labels = all_b_labels[b][keep_conf]
            keep_nms = batched_nms(b_boxes, b_scores, b_labels, iou_threshold=0.45)

            all_preds.append({
                "boxes": b_boxes[keep_nms].cpu(),
                "scores": b_scores[keep_nms].cpu(),
                "labels": b_labels[keep_nms].cpu(),
            })

            gt_mask_b = all_g_masks[b]
            all_gts.append({
                "boxes": all_g_boxes[b][gt_mask_b].cpu(),
                "labels": all_g_labels[b][gt_mask_b].cpu(),
            })

    map_50, ap50_per_class = compute_map(all_preds, all_gts, iou_thresh=0.50)
    map_75, _ = compute_map(all_preds, all_gts, iou_thresh=0.75)
    per_class_acc = (class_correct / class_total.clamp(min=1)) * 100

    return {
        "map_50": map_50,
        "map_75": map_75,
        "ap50_per_class": ap50_per_class,
        "cls_acc": (correct_cls / max(1, total_gt)) * 100,
        "per_class_acc": per_class_acc,
        "mean_iou": torch.cat(all_ious).mean().item(),
        "pos_obj": torch.cat(pos_obj_probs).mean().item(),
        "neg_obj": torch.cat(neg_obj_probs).mean().item(),
    }

def main():
    device = select_device()
    model = YOLOv8GridDetector().to(device)
    state_dict = torch.load("model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    print("Loading validation dataset...")
    val_ds = YOLO_Dataset(split="val", grid_size=GRID_SIZE)
    val_metrics = evaluate_split(model, val_ds, device)

    print("\n" + "=" * 55)
    print("         BAYES LIMIT DIAGNOSTIC REPORT (VAL)")
    print("=" * 55)
    print(f"End-to-End mAP@50:          {val_metrics['map_50']:.4f}  (14x14 Anchor Ceiling: ~0.62-0.68)")
    print(f"End-to-End mAP@75:          {val_metrics['map_75']:.4f}  (Tight localization)")
    print(f"Cell Classification Acc:    {val_metrics['cls_acc']:.2f}%   (Bayes Ceiling: ~92-95%)")
    print(f"Cell Mean Box IoU:          {val_metrics['mean_iou']:.4f}  (Bayes Ceiling: ~0.82-0.88)")
    print(f"Avg Objectness (Pos / Neg): {val_metrics['pos_obj']:.3f} / {val_metrics['neg_obj']:.3f}  (Ideal: 1.000 / 0.000)")
    print("-" * 55)
    print(f"{'Class':<15} | {'Cell Acc':>9} | {'AP@50':>10}")
    print("-" * 55)
    for i, name in enumerate(VOC_CLASSES):
        acc = val_metrics["per_class_acc"][i].item()
        ap = val_metrics["ap50_per_class"][i]
        print(f"{name:<15} | {acc:8.1f}% | {ap:10.4f}")
    print("=" * 55)

if __name__ == "__main__":
    main()
