import torch

class LS:                      # ordinary least-squares
    def residual(self, y_pred, y_true):
        return y_true - y_pred
