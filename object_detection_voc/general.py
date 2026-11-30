from torch.nn import CrossEntropyLoss, MSELoss, Module, Conv2d, Sequential
from torchvision.models import resnet50


IMG_SIZE = 224
GRID_SIZE = 7

class YOLO_Loss(Module):
    def __init__(self):
        super(YOLO_Loss, self).__init__()
        self.CE = CrossEntropyLoss()
        self.MSE = MSELoss()

    def forward(self, output, Y):
        target_class = Y[:, 0].long()
        target_box = Y[:, 1:]
        loss = self.CE(output[:, :21], target_class)

        mask = (target_class == 0).unsqueeze(1)
        loss += self.MSE(output[:, 21:] + (target_box - output[:, 21:]) * mask, target_box).mean()
        return loss

def get_model():
    model = resnet50(pretrained=True)
    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    model = Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4,
        Conv2d(2048, 25, kernel_size=1)
    )
    return model