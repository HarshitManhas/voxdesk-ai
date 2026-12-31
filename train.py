"""Train the digit CNN from the standard Keras MNIST split."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def train(path):
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("MNIST checksum mismatch")
    data = np.load(path)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x = torch.from_numpy(data["x_train"]).unsqueeze(1)
    y = torch.from_numpy(data["y_train"]).long()
    model = nn.Sequential(
        nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(24 * 7 * 7, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, 10)
    ).to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for epoch in range(4):
        for ix in torch.randperm(len(x)).split(128):
            batch = (x[ix].float() / 255).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(batch), y[ix])
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/4 complete", flush=True)
    model.eval()
    torch.jit.script(model).save(str(ROOT / 'digits.pt'))
    test = torch.from_numpy(data["x_test"]).unsqueeze(1)
    with torch.inference_mode():
        pred = torch.cat([model(b.float()/255).argmax(1) for b in test.split(256)])
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (data["y_test"], pred.numpy()), 1)
    metrics = {"correct": int(matrix.trace()), "total": len(test),
               "confusion_matrix": matrix.tolist()}
    print(metrics)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train(Path(sys.argv[1] if len(sys.argv) > 1 else 'mnist.npz'))
