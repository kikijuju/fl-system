# client.py - 클라이언트 + PVC 로컬 체크포인트
import os, time
import torch, flwr as fl
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from ckpt import save_ckpt, load_ckpt, exists
from model import SmallCNN

SERVER = os.environ["SERVER_ADDR"]
CLIENT_ID = os.environ["CLIENT_ID"]
SHARD = int(os.environ["SHARD"])
TOTAL_SHARDS = int(os.environ["TOTAL_SHARDS"])
EPOCHS = int(os.environ["EPOCHS"])

CKPT_DIR = f"/ckpt/{CLIENT_ID}"
LATEST = f"{CKPT_DIR}/latest.pt"

class MnistClient(fl.client.NumPyClient):
    def __init__(self):
        self.model = SmallCNN()
        self.opt = torch.optim.Adam(self.model.parameters())
        self.epoch = 0

        if exists(LATEST):
            ckpt = load_ckpt(LATEST)
            self.model.load_state_dict(ckpt["model"])
            self.opt.load_state_dict(ckpt["opt"])
            self.epoch = ckpt["epoch"]
            print(f"[{CLIENT_ID}] Resume epoch {self.epoch}")

        tfm = transforms.Compose([transforms.ToTensor()])
        full = datasets.MNIST("/data", train=True, download=True, transform=tfm)
        idx = list(range(SHARD, len(full), TOTAL_SHARDS))
        self.loader = DataLoader(Subset(full, idx), batch_size=32, shuffle=True)

    def get_parameters(self):
        return [p.detach().numpy() for p in self.model.state_dict().values()]

    def fit(self, params, config):
        for p, v in zip(self.model.state_dict().values(), params):
            p.copy_(torch.tensor(v))

        for _ in range(EPOCHS):
            for x, y in self.loader:
                self.opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.model(x), y)
                loss.backward()
                self.opt.step()
            self.epoch += 1

            save_ckpt(
                LATEST,
                model=self.model.state_dict(),
                opt=self.opt.state_dict(),
                epoch=self.epoch
            )

        return self.get_parameters(), len(self.loader.dataset), {}

while True:
    try:
        fl.client.start_numpy_client(SERVER, MnistClient())
        break
    except Exception as e:
        print("Retry:", e)
        time.sleep(2)
