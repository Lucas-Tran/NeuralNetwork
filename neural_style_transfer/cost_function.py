from torch.nn import *
from torchvision.models import vgg19, VGG19_Weights
import torch


class Cost(Module):
    def __init__(self, device, content_image, style_image, content_layer, style_layers, style_weights):
        super(Cost, self).__init__()
        self.cnn = vgg19(weights=VGG19_Weights.DEFAULT).features[:30].eval().to(device)
        for param in self.cnn.parameters():
            param.requires_grad = False
        for layer in self.cnn.modules():
            if isinstance(layer, ReLU):
                layer.inplace = False

        self.content_layer = content_layer
        self.style_layers = style_layers
        self.style_weights = style_weights

        with torch.no_grad():
            self.content, _ = self.get_features(content_image.to(device))
            _, style_outs = self.get_features(style_image.to(device))

            self.style_grams = [self.compute_gram(s) for s in style_outs]

    def get_features(self, x):
        content_out = None
        style_outs = []
        for name, layer in self.cnn.named_children():
            x = layer(x)
            if name == self.content_layer:
                content_out = x
            if name in self.style_layers:
                style_outs.append(x)
        return content_out, style_outs

    def compute_gram(self, feature_map):
        unrolled = feature_map.view(feature_map.size(0), -1)
        return (unrolled @ unrolled.t()) / unrolled.numel()

    def forward(self, output):
        out_content, out_style_outs = self.get_features(output)

        total_loss = torch.mean((out_content - self.content) ** 2)
        for out_s, style_gram, weight in zip(out_style_outs, self.style_grams, self.style_weights):
            out_gram = self.compute_gram(out_s)
            total_loss += weight * torch.mean((out_gram - style_gram) ** 2)

        tv_weight = 1e-4  # Adjust between 1e-5 and 1e-3
        tv_loss = torch.sum(torch.abs(output[:, :, :-1] - output[:, :, 1:])) + \
                  torch.sum(torch.abs(output[:, :-1, :] - output[:, 1:, :]))
        total_loss += tv_weight * tv_loss

        return total_loss
