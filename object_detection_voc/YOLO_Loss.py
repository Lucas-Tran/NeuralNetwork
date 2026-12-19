from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss, Module
import torch
from torchvision.ops import complete_box_iou_loss
from general import anchor_boxes


class YOLO_Loss(Module):


    def __init__(self, obj_weight, no_obj_weight, class_weight, box_weight):
        super(YOLO_Loss, self).__init__()
        self.obj_weight = obj_weight
        self.no_obj_weight = no_obj_weight
        self.class_weight = class_weight
        self.box_weight = box_weight

        self.bce = BCEWithLogitsLoss(reduction="none")
        self.ce = CrossEntropyLoss(reduction="none")

    def forward(self, output, Y):
        total_loss = 0
        for i in range(anchor_boxes.size(0)):
            index_output = i * 25
            index_label = i * 6
            total_loss += self.calculate_loss_single_box(output[:, index_output:index_output+25], Y[:, index_label:index_label+6])
        return total_loss

    def calculate_loss_single_box(self, output, Y):
        # output shape: (Batch, 25, 7, 7) -> [conf_logit (0), classes (1:21), x (21), y (22), w (23), h (24)]
        # Y shape:      (Batch, 6, 7, 7)  -> [obj_mask (0), class_idx (1), x (2), y (3), w (4), h (5)]
        batch_size = output.size(0)
        obj_mask = Y[:, 0] == 1.0  # Boolean mask (Batch, 7, 7)

        # 1. Objectness Loss (BCE on channel 0)
        pred_conf_logits = output[:, 0]
        target_conf = Y[:, 0]

        raw_loss = self.bce(pred_conf_logits, target_conf)
        obj_loss = (raw_loss * obj_mask).sum()
        no_obj_loss = (raw_loss * ~obj_mask).sum()

        # 2. Classification Loss (CE on channels 1:21 vs Y channel 1)
        pred_classes = output[:, 1:21]
        target_classes = (Y[:, 1]).long()

        class_loss = (self.ce(pred_classes, target_classes) * obj_mask).sum()

        # 3. Bounding Box Loss (MSE on output channels 21:25 vs Y channels 2:6)

        pred_boxes = output[:, 21:25].permute(0, 2, 3, 1)[obj_mask]
        target_boxes = Y[:, 2:6].permute(0, 2, 3, 1)[obj_mask]

        if pred_boxes.numel() > 0:
            box_loss = complete_box_iou_loss(pred_boxes, target_boxes, reduction="sum")
        else:
            box_loss = torch.tensor(0.0, device=output.device)

        total_loss =  ((
            obj_loss * self.obj_weight +
            no_obj_loss * self.no_obj_weight +
            class_loss * self.class_weight +
            box_loss * self.box_weight
        ) / batch_size)
        return total_loss