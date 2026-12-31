"""Start the app in its container: fetch the data and the API key, then run Streamlit.

DATA_BUCKET     S3 bucket with the files below. Without it, data/ must already hold them.
KEY_PARAMETER   Parameter Store name of the Anthropic key. Without a key only the chat is off.
MAX_HOURS       The app stops itself after this many hours, so a forgotten one costs little.
"""

import os
import sys
from pathlib import Path

REQUIRED = ("clean.parquet", "forecasts.parquet")
OPTIONAL = ("past_forecasts.parquet",)


def fetch_data(s3, bucket, folder):
    """Download the files. End with a clear message if one that the app needs isn't there."""
    for name in REQUIRED + OPTIONAL:
        try:
            s3.download_file(bucket, name, str(Path(folder) / name))
        except s3.exceptions.ClientError as error:
            if error.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise
            if name in REQUIRED:
                sys.exit(f"{name} is not in the bucket {bucket}. Upload it and start again.")
            print(f"{name} is not in the bucket, so the past forecasts are left out.")


def fetch_key(ssm, name):
    """Return the saved API key, or None if there is none."""
    try:
        return ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
    except ssm.exceptions.ParameterNotFound:
        print("No API key is saved, so the chat is off.")
        return None


def command(hours):
    """Return the command that runs the app and ends it after some hours."""
    return [
        "timeout",
        f"{float(hours):g}h",
        "streamlit",
        "run",
        "app.py",
        # The config file only lets in this computer. Here the AWS firewall decides who gets in.
        "--server.address=0.0.0.0",
        "--server.port=8501",
        "--server.headless=true",
        "--server.fileWatcherType=none",
    ]


def main():
    bucket, parameter = os.environ.get("DATA_BUCKET"), os.environ.get("KEY_PARAMETER")
    if bucket or parameter:
        import boto3

        if bucket:
            fetch_data(boto3.client("s3"), bucket, "data")
        if parameter and (key := fetch_key(boto3.client("ssm"), parameter)):
            os.environ["ANTHROPIC_API_KEY"] = key
    run = command(os.environ.get("MAX_HOURS", "3"))
    os.execvp(run[0], run)


if __name__ == "__main__":
    main()
