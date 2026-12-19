import torch
from torch.nn import *
import json


class ModelUNet(Module):
    def __init__(self, architecture_json_path):
        super(ModelUNet, self).__init__()
        with open(architecture_json_path, 'r') as f:
            architecture = json.load(f)

        if len(architecture["downsampling"]) != len(architecture["upsampling"]):
            raise ValueError("The number of downsampling layers must be equal to the number of upsampling layers!")

        prev_channels = architecture["input"]["channels"]
        def load_conv_list(kernel_sizes, channels, activations):
            nonlocal prev_channels
            conv_list = ModuleList()
            bn_list = ModuleList()
            activation_list = ModuleList()
            for conv_size, channels, activation in zip(kernel_sizes, channels, activations):
                conv_list.append(
                    Conv2d(in_channels=prev_channels, out_channels=channels, kernel_size=conv_size, padding="same"))
                match activation:
                    case "relu":
                        activation_list.append(ReLU())
                    case "tanh":
                        activation_list.append(Tanh())
                    case "sigmoid":
                        activation_list.append(Sigmoid())
                    case "linear":
                        activation_list.append(Identity())
                prev_channels = channels
            return conv_list, activation_list

        self.downsampling_convs = ModuleList()
        self.downsampling_activations = ModuleList()
        self.downsampling_poolings = ModuleList()
        for downsampling in architecture["downsampling"]:
            conv, activations = load_conv_list(
                downsampling["kernel_sizes"], downsampling["channels"], downsampling["activations"]
            )
            self.downsampling_convs.append(conv)
            self.downsampling_activations.append(activations)

            pooling_dict = downsampling["pooling"]
            match pooling_dict["type"]:
                case "max":
                    self.downsampling_poolings.append(MaxPool2d(kernel_size=pooling_dict["kernel_size"], stride=pooling_dict["stride"]))
                case "average":
                    self.downsampling_poolings.append(AvgPool2d(kernel_size=pooling_dict["kernel_size"], stride=pooling_dict["stride"]))

        self.bottommost_convs, self.bottommost_activations = load_conv_list(
            architecture["bottommost"]["kernel_sizes"],
            architecture["bottommost"]["channels"],
            architecture["bottommost"]["activations"]
        )

        self.upsampling_trans_convs = ModuleList()
        self.upsampling_convs = ModuleList()
        self.upsampling_activations = ModuleList()
        for upsampling, (pooling, skip_channels) in zip(
                    architecture["upsampling"],
                    map(
                        lambda downsampling: (downsampling["pooling"], downsampling["channels"][-1]),
                        reversed(architecture["downsampling"]),
                    ),
            ):
            self.upsampling_trans_convs.append(ConvTranspose2d(
                in_channels=prev_channels,
                out_channels=upsampling["trans_conv_channels"],
                kernel_size=pooling["kernel_size"],
                stride=pooling["stride"]
            ))
            prev_channels = upsampling["trans_conv_channels"] + skip_channels

            convs, activations = load_conv_list(
                upsampling["kernel_sizes"], upsampling["channels"], upsampling["activations"]
            )
            self.upsampling_convs.append(convs)
            self.upsampling_activations.append(activations)

    def forward(self, x):
        cache = []
        for convs, activations, pooling in zip(self.downsampling_convs, self.downsampling_activations, self.downsampling_poolings):
            for conv, activation in zip(convs, activations):
                x = conv(x)
                x = activation(x)
            cache.append(x)
            x = pooling(x)

        for conv, activation in zip(self.bottommost_convs, self.bottommost_activations):
            x = conv(x)
            x = activation(x)

        for upsampling, skip, convs, activations in zip(self.upsampling_trans_convs, reversed(cache), self.upsampling_convs, self.upsampling_activations):
            x = upsampling(x)
            x = torch.cat([x, skip], dim=1)
            for conv, activation in zip(convs, activations):
                x = conv(x)
                x = activation(x)

        return x