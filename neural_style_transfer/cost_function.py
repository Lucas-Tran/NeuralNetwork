from torch.nn import *
from torchvision.models import vgg19, VGG19_Weights
import torch

class Cost(Module):
    def __init__(self, device, content_image, style_image, content_layer, style_layers, style_weights):
        super(Cost, self).__init__()
        self.cnn = vgg19(weights=VGG19_Weights.DEFAULT).features[:29].eval().to(device)
        for param in self.cnn.parameters():
            param.requires_grad = False


        self.content_layer = content_layer
        self.style_layers = style_layers
        self.style_weights = style_weights

        with torch.no_grad():
            self.content = self.get_features_content(content_image.to(device))
            self.style_grams = self.get_grams(style_image.to(device))



    def get_features_content(self, x):
        for name, layer in self.cnn.named_children():
            x = layer(x)
            if name == self.content_layer:
                return x

    def get_grams(self, x):
        style_outs = []
        for name, layer in self.cnn.named_children():
            x = layer(x)
            if name in self.style_layers:
                style_outs.append(x)

        grams = []
        for style_out in style_outs:
            unrolled = style_out.view(style_out.size(0), -1)
            grams.append(unrolled @ unrolled.t())
        return grams

    def forward(self, output):
        total_loss = torch.sum((self.get_features_content(output) - self.content) ** 2)
        for out_gram, style_gram, weight in zip(self.get_grams(output), self.style_grams, self.style_weights):
            total_loss += weight * torch.sum((out_gram - style_gram) ** 2)
        return total_loss