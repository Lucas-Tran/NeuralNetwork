from torch.nn import *
import torch
import json

class _GRUCell(Module):
    def __init__(self, input_size, output_size, activation):
        super(_GRUCell, self).__init__()
        self.out = Linear(output_size + input_size, output_size)
        self.activation = activation

        self.update = Linear(output_size + input_size, output_size)
        self.relevant = Linear(output_size + input_size, output_size)

        self.output_size = output_size
        self.a_prev = None

    def reset(self):
        self.a_prev = None

    def forward(self, x):
        if self.a_prev is None:
            self.a_prev = torch.zeros(x.size(0), self.output_size, device=x.device, dtype=x.dtype)
        gamma_r = torch.sigmoid(self.relevant(torch.cat([x, self.a_prev], dim=-1)))
        c_til = self.activation(self.out(torch.cat([x, self.a_prev * gamma_r], dim=-1)))

        gamma_u = torch.sigmoid(self.update(torch.cat([x, self.a_prev], dim=-1)))
        c = gamma_u * c_til + (1 - gamma_u) * self.a_prev
        self.a_prev = c
        return c

class _LSTMCell(Module):
    def __init__(self, input_size, output_size, activation1, activation2):
        super(_LSTMCell, self).__init__()
        self.out = Linear(output_size + input_size, output_size)
        self.activation1 = activation1
        self.activation2 = activation2

        self.update = Linear(output_size + input_size, output_size)
        self.forget = Linear(output_size + input_size, output_size)
        self.output = Linear(output_size + input_size, output_size)

        self.output_size = output_size
        self.a_prev = None
        self.c_prev = None

    def reset(self):
        self.a_prev = None
        self.c_prev = None

    def forward(self, x):
        if self.a_prev is None:
            self.a_prev = torch.zeros(x.size(0), self.output_size, device=x.device, dtype=x.dtype)
            self.c_prev = torch.zeros(x.size(0), self.output_size, device=x.device, dtype=x.dtype)
        concatenated = torch.cat([x, self.a_prev], dim=-1)

        c_til = self.activation1(self.out(concatenated))

        gamma_u = torch.sigmoid(self.update(concatenated))
        gamma_f = torch.sigmoid(self.forget(concatenated))
        gamma_o = torch.sigmoid(self.output(concatenated))

        c = gamma_u * c_til + gamma_f * self.c_prev

        a = gamma_o * self.activation2(c)
        self.c_prev = c
        self.a_prev = a
        return a

class _regular(Module):
    def __init__(self, input_size, output_size, activation):
        super(_regular, self).__init__()
        self.out = Linear(output_size + input_size, output_size)
        self.activation = activation

        self.output_size = output_size
        self.a_prev = None

    def reset(self):
        self.a_prev = None

    def forward(self, x):
        if self.a_prev is None:
            self.a_prev = torch.zeros(x.size(0), self.output_size, device=x.device, dtype=x.dtype)
        a = self.activation(self.out(torch.cat([x, self.a_prev], dim=-1)))
        self.a_prev = a
        return a

class _fully_connected(Module):
    def __init__(self, input_size, output_size, activation):
        super(_fully_connected, self).__init__()
        self.out = Linear(input_size, output_size)
        self.activation = activation

    def reset(self):
        pass

    def forward(self, x):
        return self.activation(self.out(x))

def _select_activation(name):
    match name:
        case "relu":
            return ReLU()
        case "tanh":
            return Tanh()
        case "sigmoid":
            return Sigmoid()
        case "linear":
            return Identity()

class ModelRNN(Module):
    def __init__(self, architecture_json_path):
        super(ModelRNN, self).__init__()

        with open(architecture_json_path, 'r') as f:
            architecture = json.load(f)

        self.layers = ModuleList()
        self.dropouts = ModuleList()
        prev_size = architecture['input_size']
        for layer in architecture['layers']:
            match layer['type']:
                case "GRU":
                    self.layers.append(_GRUCell(
                        prev_size,
                        layer["output_size"],
                        _select_activation(layer['activation']),
                    ))
                case "LSTM":
                    self.layers.append(_LSTMCell(
                        prev_size,
                        layer['output_size'],
                        _select_activation(layer['activation1']),
                        _select_activation(layer['activation2'])
                    ))
                case "regular":
                    self.layers.append(_regular(
                        prev_size,
                        layer["output_size"],
                        _select_activation(layer['activation']),
                    ))
                case "fully_connected":
                    self.layers.append(_fully_connected(
                        prev_size,
                        layer["output_size"],
                        _select_activation(layer['activation']),
                    ))
            self.dropouts.append(Dropout(layer.get("dropout", 0)))
            prev_size = layer["output_size"]

    def reset(self):
        for layer in self.layers:
            layer.reset()

    def forward(self, x):
        for layer, dropout in zip(self.layers, self.dropouts):
            x = layer(x)
            x = dropout(x)
        return x