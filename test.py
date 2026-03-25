import pandas as pd
import s3fs

MY_BUCKET = "remiguy"
CHEMIN_FICHIER = "diffusion/mep/data/raw/creditcard.parquet"

fs = s3fs.S3FileSystem(
    client_kwargs={"endpoint_url": "https://minio.lab.sspcloud.fr"}
)

df = pd.read_parquet(
    f"s3://{MY_BUCKET}/{CHEMIN_FICHIER}",
    filesystem=fs
)

print(df.shape)
print(df.head())