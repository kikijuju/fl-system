# server_run.py - 서버 + Blob 체크포인트
import os
import flwr as fl
import numpy as np
from ckpt import save_ckpt, load_ckpt, exists
from blob_store import BlobStore

RUN_ID = os.environ.get("RUN_ID", "test-run")
ROUNDS = int(os.environ.get("ROUNDS", "3"))

BLOB_CONN = os.environ["AZURE_STORAGE_CONNECTION_STRING"]
BLOB_CONTAINER = os.environ["BLOB_CONTAINER"]

CKPT_DIR = "/tmp/server_ckpt"
LATEST = f"{CKPT_DIR}/latest.pt"

blob = BlobStore(BLOB_CONN, BLOB_CONTAINER)

class LogFedAvg(fl.server.strategy.FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        aggregated, _ = super().aggregate_fit(rnd, results, failures)
        if aggregated:
            save_ckpt(
                f"{CKPT_DIR}/round-{rnd:04d}.pt",
                round=rnd,
                weights=aggregated
            )
            save_ckpt(LATEST, round=rnd, weights=aggregated)

            blob.upload(
                LATEST,
                f"fl/{RUN_ID}/server/latest.pt"
            )
            blob.upload(
                f"{CKPT_DIR}/round-{rnd:04d}.pt",
                f"fl/{RUN_ID}/server/round-{rnd:04d}.pt"
            )
        return aggregated, {}

def load_initial_parameters():
    if blob.exists(f"fl/{RUN_ID}/server/latest.pt"):
        blob.download(f"fl/{RUN_ID}/server/latest.pt", LATEST)
        ckpt = load_ckpt(LATEST)
        print(f"[SERVER] Resuming from round {ckpt['round']}")
        return fl.common.ndarrays_to_parameters(ckpt["weights"])
    return None

strategy = LogFedAvg(
    min_fit_clients=2,
    min_available_clients=2,
    initial_parameters=load_initial_parameters(),
)

fl.server.start_server(
    server_address="0.0.0.0:8080",
    config={"num_rounds": ROUNDS},
    strategy=strategy
)
