"""Backend-independent dense layer."""


def inference(x, w, b):
    return x @ w + b
