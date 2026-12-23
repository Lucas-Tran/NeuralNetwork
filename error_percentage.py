import torch


def calculate_error_multiple_classes(output, label):
    predictions = torch.argmax(output, dim=-1)
    return (predictions != label).sum()

def calculate_error_multiple_classes_multiple_outputs(output, label):
    predictions = torch.argmax(output, dim=-1)
    return (predictions != label).sum() / output.size(1)


def calculate_error_binary(output, label):
    predictions = output > 0
    return (predictions != label).sum()