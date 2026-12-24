"""Solutions for live_practice.py: try the exercises yourself first!

From the chapter folder: python lessons/live_solutions.py
Uses your real AWS account. It uploads three tiny files to rag-lesson/ in your bucket
and deletes the same three at the end.
"""

import os
import tempfile
from pathlib import Path

import boto3
from dotenv import load_dotenv
from langchain_community.document_loaders import (
    CSVLoader,
    PyPDFLoader,
    S3FileLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)

load_dotenv()

CHAPTER = Path(__file__).parent.parent
BUCKET = os.getenv("S3_BUCKET")
PREFIX = "rag-lesson/"
FILES = ["TextLoaderFile.txt", "TextLoaderFile.csv", "TextLoaderFile.docx"]

s3 = boto3.client("s3")

LOADERS = {
    ".txt": TextLoader,
    ".csv": CSVLoader,
    ".docx": UnstructuredWordDocumentLoader,
    ".pdf": PyPDFLoader,
}


def load_file(path):
    extension = Path(path).suffix
    loader = LOADERS[extension](path)
    return loader.load()


def list_keys(prefix):
    response = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
    return [item["Key"] for item in response.get("Contents", [])]


def load_s3_file(key):
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / Path(key).name)
        s3.download_file(BUCKET, key, path)
        docs = load_file(path)
    for doc in docs:
        doc.metadata["source"] = f"s3://{BUCKET}/{key}"
    return docs


def load_s3_folder(prefix):
    all_docs = []
    for key in list_keys(prefix):
        if Path(key).suffix not in LOADERS:
            print("skipped:", key)
            continue
        all_docs.extend(load_s3_file(key))
    return all_docs


# Live 1: upload
print("\n===== Live 1: upload =====")
for name in FILES:
    s3.upload_file(str(CHAPTER / name), BUCKET, PREFIX + name)
    print("uploaded:", PREFIX + name)

# Live 2: list
# S3 sorts by key, so the order is csv, docx, txt.
print("\n===== Live 2: list =====")
print(list_keys(PREFIX))

# Live 3: load
print("\n===== Live 3: load =====")
docs = load_s3_folder(PREFIX)
print(len(docs), "documents")
for doc in docs:
    print(doc.metadata["source"])

# Live 4: the LangChain shortcut
# S3FileLoader uses the unstructured package for every file type, never CSVLoader.
# So the CSV needs an extra package, and you would not get one document per row.
print("\n===== Live 4: S3FileLoader =====")
docs = S3FileLoader(BUCKET, PREFIX + "TextLoaderFile.txt").load()
print(len(docs), docs[0].metadata)
try:
    docs = S3FileLoader(BUCKET, PREFIX + "TextLoaderFile.csv").load()
    print(len(docs), docs[0].metadata)
except Exception as e:
    print("Error:", e)

# Live 5: clean up
print("\n===== Live 5: clean up =====")
for name in FILES:
    s3.delete_object(Bucket=BUCKET, Key=PREFIX + name)
print("left in the folder:", list_keys(PREFIX))
