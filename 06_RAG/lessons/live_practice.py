"""Live practice: the same S3 steps with your real AWS account.

From the chapter folder, run: python lessons/live_practice.py
Do practice.py first, and the "Set up S3" steps in README.md.
Replace each TODO print with your code. Solutions: live_solutions.py.

It uploads three tiny files to the folder rag-lesson/ in your bucket. Live 5 deletes them.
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

# Paste your LOADERS, load_file, list_keys, load_s3_file and load_s3_folder from
# practice.py here. They work without changes: only `s3` and BUCKET are different.


# ---------------------------------------------------------------------------
# Live 1: upload
# For each name in FILES, call:
#     s3.upload_file(str(CHAPTER / name), BUCKET, PREFIX + name)
# Print each key. Then look at the files in the S3 console.
# ---------------------------------------------------------------------------
print("\n===== Live 1: upload =====")
print("TODO: Live 1")


# ---------------------------------------------------------------------------
# Live 2: list
# Print list_keys(PREFIX).
# GUESS FIRST: does S3 return them in the order you uploaded them?
# ---------------------------------------------------------------------------
print("\n===== Live 2: list =====")
print("TODO: Live 2")


# ---------------------------------------------------------------------------
# Live 3: load
# docs = load_s3_folder(PREFIX)
# Print the length, and the source of every document.
# ---------------------------------------------------------------------------
print("\n===== Live 3: load =====")
print("TODO: Live 3")


# ---------------------------------------------------------------------------
# Live 4: the LangChain shortcut
# S3FileLoader does the download and the source for you:
#     docs = S3FileLoader(BUCKET, PREFIX + "TextLoaderFile.txt").load()
# 1. Print the length and the metadata of the first document.
# 2. Try the CSV too, inside try/except, and print the error.
# GUESS FIRST: will it use CSVLoader for the CSV?
# ---------------------------------------------------------------------------
print("\n===== Live 4: S3FileLoader =====")
print("TODO: Live 4")


# ---------------------------------------------------------------------------
# Live 5: clean up
# For each name in FILES: s3.delete_object(Bucket=BUCKET, Key=PREFIX + name)
# Then print list_keys(PREFIX). It should be [].
# ---------------------------------------------------------------------------
print("\n===== Live 5: clean up =====")
print("TODO: Live 5")
