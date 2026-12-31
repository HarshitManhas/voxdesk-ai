"""Export the trained TorchScript parameters for the NumPy runtime."""
import torch
import numpy as np

cnn = torch.jit.load("digits.pt", map_location="cpu")
np.savez("models/digits.npz", **{k: v.numpy() for k, v in cnn.state_dict().items()})
