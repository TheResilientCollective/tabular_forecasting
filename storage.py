from __future__ import annotations

import io
import os
from functools import lru_cache

import boto3
import ijson
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

from forecasting import load_env_token

ENDPOINT_URL = os.environ.get("S3_ENDPOINT_URL", "https://oss.resilientservice.mooo.com")
BUCKET = os.environ.get("S3_BUCKET", "resilentpublic")
REGION = "us-east-1"

ILI_PREFIX = "latest/sandiego_epidemiology_ili"
ILI_INPUT = f"{ILI_PREFIX}/processed_by_disease"
ILI_ORIGINAL = f"{ILI_PREFIX}/forecast"
ILI_OUTPUT = f"{ILI_PREFIX}/forecast_tabular"
POSITIVITY_PREFIX = "latest/sandiego_epidemiology_testing_v2"
POSITIVITY_INPUT = f"{POSITIVITY_PREFIX}/validated_epi_schema"
POSITIVITY_OUTPUT = f"{POSITIVITY_PREFIX}/forecast_tabular"
MPOX_INPUT = "pathogens/mpox/aggregated/mpox_aggregated_geo.geojson"
MPOX_ORIGINAL = "latest/pathogens/mpox/forecast"
MPOX_OUTPUT = "latest/pathogens/mpox/forecast_tabular"


def has_credentials() -> bool:
    return load_env_token("AWS_ACCESS_KEY_ID") and load_env_token("AWS_SECRET_ACCESS_KEY")


@lru_cache(maxsize=1)
def client():
    signed = has_credentials()
    config = Config(
        signature_version="s3v4" if signed else UNSIGNED,
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        region_name=REGION,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID") if signed else None,
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY") if signed else None,
        config=config,
    )


def _missing(key: str, run_notebook: str | None) -> FileNotFoundError:
    message = f"s3://{BUCKET}/{key} is missing"
    if run_notebook is not None:
        message += f"; run {run_notebook} to generate it"
    return FileNotFoundError(message)


def _open(key: str, run_notebook: str | None = None):
    try:
        return client().get_object(Bucket=BUCKET, Key=key)["Body"]
    except ClientError as error:
        if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
            raise _missing(key, run_notebook) from error
        raise


def read_csv(key: str, run_notebook: str | None = None, **kwargs) -> pd.DataFrame:
    with _open(key, run_notebook) as body:
        return pd.read_csv(io.BytesIO(body.read()), **kwargs)


def write_csv(frame: pd.DataFrame, key: str, **kwargs) -> None:
    if not has_credentials():
        raise RuntimeError(
            f"writing s3://{BUCKET}/{key} needs AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY "
            "in the environment or in .env"
        )
    body = frame.to_csv(**kwargs).encode("utf-8")
    client().put_object(Bucket=BUCKET, Key=key, Body=body, ContentType="text/csv")


@lru_cache(maxsize=1)
def read_mpox_history() -> pd.DataFrame:
    rows = []
    with _open(MPOX_INPUT) as body:
        for properties in ijson.items(body, "features.item.properties"):
            rows.append(
                {
                    "Jurisdiction": properties["Jurisdiction"],
                    "date_week_start": properties["date_week_start"],
                    "Cases": float(properties["Cases"]),
                    "Week_Type": properties["Week_Type"],
                }
            )
    frame = pd.DataFrame(rows, columns=["Jurisdiction", "date_week_start", "Cases", "Week_Type"])
    frame["date_week_start"] = pd.to_datetime(frame["date_week_start"])
    return frame
