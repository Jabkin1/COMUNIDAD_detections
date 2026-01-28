import torch
from torchvision.ops import nms

def xywh_to_xyxy(box):
    x, y, w, h = box
    return torch.tensor([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ])

def parse_yolov10_output(raw):
    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"Unexpected YOLO output shape: {raw.shape}")
    return raw[:, :6]

def postprocess(preds, conf_thresh, min_size, tile_w, tile_h, iou_thresh=0.45):
    preds = parse_yolov10_output(preds)

    boxes = []
    scores = []

    for pred in preds:
        score = pred[4] * pred[5]
        if score < conf_thresh:
            continue

        box = xywh_to_xyxy(pred[:4])

        # normalized → pixel coords
        if box.max() <= 1.0:
            box[[0, 2]] *= tile_w
            box[[1, 3]] *= tile_h

        w = box[2] - box[0]
        h = box[3] - box[1]

        if max(w, h) < min_size:
            continue

        boxes.append(box)
        scores.append(score)

    if not boxes:
        return []

    boxes = torch.stack(boxes)
    scores = torch.tensor(scores)

    keep = nms(boxes, scores, iou_thresh)
    return [(boxes[i], float(scores[i])) for i in keep]