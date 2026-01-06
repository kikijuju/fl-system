# blob_store.py - Azure Blob 저장소
from azure.storage.blob import BlobServiceClient
from pathlib import Path

class BlobStore:
    def __init__(self, conn_str, container):
        self.client = BlobServiceClient.from_connection_string(conn_str)
        self.container = self.client.get_container_client(container)

    def upload(self, local_path, blob_path):
        with open(local_path, "rb") as f:
            self.container.upload_blob(
                name=blob_path,
                data=f,
                overwrite=True
            )

    def download(self, blob_path, local_path):
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            stream = self.container.download_blob(blob_path)
            f.write(stream.readall())

    def exists(self, blob_path):
        return self.container.get_blob_client(blob_path).exists()
