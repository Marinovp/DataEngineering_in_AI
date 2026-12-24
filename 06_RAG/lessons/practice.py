"""Practice for the document loader source files, plus loading files from S3.

From the chapter folder, run: python lessons/practice.py
Follow README.md: Exercises 1 -> 11, then live_practice.py.
Replace each TODO print with your code. Checks for each exercise are in README.md.

No AWS account needed: FakeS3 is a pretend S3 with the same methods as the real one.
Solutions: solutions.py (open only after trying).
"""

import tempfile
from pathlib import Path

from fake_s3 import FakeS3
from langchain_community.document_loaders import (
    CSVLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document

CHAPTER = Path(__file__).parent.parent
TXT = str(CHAPTER / "TextLoaderFile.txt")
CSV = str(CHAPTER / "TextLoaderFile.csv")
DOCX = str(CHAPTER / "TextLoaderFile.docx")
PDF = str(CHAPTER / "High Performance Python 3rd Edition.pdf")


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


# ---------------------------------------------------------------------------
# Exercise 1: make a Document by hand
# Every loader returns Documents, so build one yourself first.
# 1. Create doc = Document(page_content=..., metadata=...) with
#    the text "Returns are accepted within 30 days."
#    and the metadata {"source": "policy.txt"}.
# 2. Print doc.page_content and doc.metadata["source"].
# ---------------------------------------------------------------------------
header("Exercise 1")
print("TODO: Exercise 1: build a Document.")


# ---------------------------------------------------------------------------
# Exercise 2: text and Word files (source: 02_multiple_loader.py)
# 1. Load TXT with TextLoader and name the result `text_docs`.
# 2. Load DOCX with UnstructuredWordDocumentLoader and name it `word_docs`.
# 3. Print the length of each, and the metadata of the first text document.
# GUESS FIRST: the handbook has 5 headings. How many documents will you get?
# ---------------------------------------------------------------------------
header("Exercise 2")
print("TODO: Exercise 2: load a text file and a Word file.")


# ---------------------------------------------------------------------------
# Exercise 3: a CSV file (source: 02_multiple_loader.py)
# 1. Load CSV with CSVLoader and name the result `csv_docs`.
# 2. Print the length, then the page_content and metadata of the first one.
# GUESS FIRST: the file has 9 lines: a header and 8 products. How many documents?
# ---------------------------------------------------------------------------
header("Exercise 3")
print("TODO: Exercise 3: load a CSV file.")


# ---------------------------------------------------------------------------
# Exercise 4: one page of a big PDF (source: 01_pdf_loaded.py)
# load() reads all 524 pages. lazy_load() hands them over one at a time.
# 1. Build loader = PyPDFLoader(PDF).
# 2. Get only the first page: first_page = next(loader.lazy_load())
# 3. Print first_page.metadata["page"] and first_page.metadata["total_pages"].
# GUESS FIRST: what number does the first page have?
# ---------------------------------------------------------------------------
header("Exercise 4")
print("TODO: Exercise 4: read one page of the PDF.")


# ---------------------------------------------------------------------------
# Exercise 5: fix the bug
# This should collect 9 documents (1 text + 8 CSV rows), but it says 2. Why?
# Write a fixed version. Keep the name `all_docs`.
# Hint: print type(all_docs[0]).
# ---------------------------------------------------------------------------
header("Exercise 5")
all_docs = []
for loader in [TextLoader(TXT), CSVLoader(CSV)]:
    all_docs.append(loader.load())
print("buggy:", len(all_docs))
print("TODO: Exercise 5: collect all 9 documents.")


# ---------------------------------------------------------------------------
# Exercise 6: pick the loader from the file name
# In chapter 04 a dict of chains replaced a long if/else. Do the same with loaders.
# 1. Create a dict LOADERS: ".txt", ".csv", ".docx" and ".pdf" -> the loader class.
# 2. Write def load_file(path): find the extension, pick the loader, and return
#    the loaded documents. You will reuse load_file() in Exercises 9 to 11.
# 3. Call load_file(CSV) and load_file(DOCX) and print both lengths.
# Hints: Path("a/b.csv").suffix is ".csv".
#        Store the class, CSVLoader, without brackets. Add (path) when you use it.
# ---------------------------------------------------------------------------
header("Exercise 6")
print("TODO: Exercise 6: write load_file().")


# ===========================================================================
# From here on the files are in S3. `s3` is the pretend client.
# With real AWS, only this line changes: s3 = boto3.client("s3")
# ===========================================================================
s3 = FakeS3()
BUCKET = "my-bucket"


# ---------------------------------------------------------------------------
# Exercise 7: what is in the bucket?
# 1. Write def list_keys(prefix): call s3.list_objects_v2(Bucket=..., Prefix=...)
#    and return a list with the "Key" of every item in response["Contents"].
# 2. Print list_keys("rag/").
# 3. Now try list_keys("nothing-here/"). It crashes! Fix it, so it returns [].
# Hint: response.get("Contents", []) gives [] when "Contents" is missing.
# ---------------------------------------------------------------------------
header("Exercise 7")
print("TODO: Exercise 7: list the files in S3.")


# ---------------------------------------------------------------------------
# Exercise 8: read a text file straight from S3
# Text needs no loader and no download.
# 1. response = s3.get_object(Bucket=BUCKET, Key="rag/overview.txt")
# 2. raw = response["Body"].read()       Print type(raw).
# 3. text = raw.decode("utf-8")          Print type(text).
# 4. Put the text in a Document named `doc`, with the metadata
#    {"source": "s3://my-bucket/rag/overview.txt"}.
# ---------------------------------------------------------------------------
header("Exercise 8")
print("TODO: Exercise 8: read text from S3 into a Document.")


# ---------------------------------------------------------------------------
# Exercise 9: download, then load
# The loaders want a file on your disk. So: download to a temporary folder, load it,
# and let Python delete the folder.
# 1. key = "rag/products.csv"
# 2. Open a temporary folder: with tempfile.TemporaryDirectory() as folder:
# 3. Inside it: path = str(Path(folder) / Path(key).name)
#               s3.download_file(BUCKET, key, path)
#               docs = load_file(path)
# 4. After the with block, print len(docs) and docs[0].metadata["source"].
# GUESS FIRST: what will the source be? Is that useful to someone next week?
# ---------------------------------------------------------------------------
header("Exercise 9")
print("TODO: Exercise 9: download a CSV from S3 and load it.")


# ---------------------------------------------------------------------------
# Exercise 10: keep the real source
# 1. Turn Exercise 9 into def load_s3_file(key).
# 2. Before returning, loop over the docs and set
#        doc.metadata["source"] = f"s3://{BUCKET}/{key}"
# 3. docs = load_s3_file("rag/products.csv"). Print the first one's metadata.
# ---------------------------------------------------------------------------
header("Exercise 10")
print("TODO: Exercise 10: write load_s3_file().")


# ---------------------------------------------------------------------------
# Exercise 11: load a whole S3 folder
# 1. Write def load_s3_folder(prefix): loop over list_keys(prefix), load each file
#    with load_s3_file(), and return one flat list of documents.
# 2. Skip files that have no loader, such as rag/logo.png, and print their names.
# 3. all_docs = load_s3_folder("rag/"). Print the length.
# Hint: if Path(key).suffix not in LOADERS:  print it, then `continue`.
# GUESS FIRST: how many documents in total?
# ---------------------------------------------------------------------------
header("Exercise 11")
print("TODO: Exercise 11: load every document in the folder.")
