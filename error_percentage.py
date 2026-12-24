import torch


def calculate_error_multiple_classes(output, label):
    predictions = torch.argmax(output, dim=-1)
    return (predictions != label).sum()

def calculate_error_multiple_classes_multiple_outputs(output, label, ignore_label=None):
    predictions = torch.argmax(output, dim=-1)
    if ignore_label is None:
        return (predictions != label).sum() / output.size(1)
    mask = label != ignore_label
    predictions = predictions[mask]
    return ((predictions != label[mask]).sum() / mask.sum()) * output.size(0)



def calculate_error_binary(output, label):
    predictions = output > 0
    return (predictions != label).sum()