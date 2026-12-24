"""Solutions for practice.py: try the exercises yourself first!

From the chapter folder: python lessons/solutions.py
No AWS account needed. FakeS3 is a pretend S3 with the same methods as the real one.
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


# Exercise 1: make a Document by hand
# A Document is only two things: the text, and a dict of facts about the text.
header("Exercise 1")
doc = Document(
    page_content="Returns are accepted within 30 days.",
    metadata={"source": "policy.txt"},
)
print(doc.page_content)
print(doc.metadata["source"])
assert doc.page_content == "Returns are accepted within 30 days."
assert doc.metadata == {"source": "policy.txt"}

# Exercise 2: text and Word files
# Both loaders put the whole file in one document. Headings don't split it.
header("Exercise 2")
text_docs = TextLoader(TXT).load()
word_docs = UnstructuredWordDocumentLoader(DOCX).load()
print("text:", len(text_docs), "word:", len(word_docs))
print(text_docs[0].metadata)
assert len(text_docs) == 1
assert len(word_docs) == 1
assert text_docs[0].metadata["source"] == TXT

# Exercise 3: a CSV file
# One document per row. The header line isn't a row: its names are repeated in each one.
header("Exercise 3")
csv_docs = CSVLoader(CSV).load()
print(len(csv_docs))
print(csv_docs[0].page_content)
print(csv_docs[0].metadata)
assert len(csv_docs) == 8
assert "name: Ethiopia Yirgacheffe" in csv_docs[0].page_content
assert csv_docs[0].metadata["row"] == 0

# Exercise 4: one page of a big PDF
# next() takes one item, so the other 523 pages are never read.
header("Exercise 4")
loader = PyPDFLoader(PDF)
first_page = next(loader.lazy_load())
print(first_page.metadata["page"], "of", first_page.metadata["total_pages"])
assert first_page.metadata["page"] == 0
assert first_page.metadata["total_pages"] == 524

# Exercise 5: fix the bug
# load() returns a list. append() adds the list itself, giving a list of 2 lists.
# extend() adds the documents that are inside it.
header("Exercise 5")
all_docs = []
for loader in [TextLoader(TXT), CSVLoader(CSV)]:
    all_docs.extend(loader.load())
print("fixed:", len(all_docs))
assert len(all_docs) == 9

# Exercise 6: pick the loader from the file name
# The dict stores classes. The (path) after LOADERS[...] is what builds the loader.
header("Exercise 6")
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


print("csv:", len(load_file(CSV)), "docx:", len(load_file(DOCX)))
assert len(load_file(CSV)) == 8
assert len(load_file(DOCX)) == 1

# From here on the files are in S3.
s3 = FakeS3()
BUCKET = "my-bucket"

# Exercise 7: what is in the bucket?
# When nothing matches, S3 leaves "Contents" out, so response["Contents"] would crash.
header("Exercise 7")


def list_keys(prefix):
    response = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
    return [item["Key"] for item in response.get("Contents", [])]


print(list_keys("rag/"))
print(list_keys("nothing-here/"))
assert len(list_keys("rag/")) == 4
assert list_keys("nothing-here/") == []

# Exercise 8: read a text file straight from S3
# S3 always gives you bytes. decode() turns them into a normal string.
header("Exercise 8")
response = s3.get_object(Bucket=BUCKET, Key="rag/overview.txt")
raw = response["Body"].read()
text = raw.decode("utf-8")
print(type(raw), type(text))
doc = Document(
    page_content=text,
    metadata={"source": "s3://my-bucket/rag/overview.txt"},
)
print(doc.metadata)
assert type(raw) is bytes
assert doc.page_content.startswith("Northwind Coffee Roasters")
assert doc.metadata["source"] == "s3://my-bucket/rag/overview.txt"

# Exercise 9: download, then load
# The documents stay in memory after the folder is deleted, but their source points to
# a file that no longer exists.
header("Exercise 9")
key = "rag/products.csv"
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / Path(key).name)
    s3.download_file(BUCKET, key, path)
    docs = load_file(path)
print(len(docs))
print(docs[0].metadata["source"])
assert len(docs) == 8
assert docs[0].metadata["source"] == path
assert not Path(path).exists()

# Exercise 10: keep the real source
# Overwrite the temporary path with the place the file really came from.
header("Exercise 10")


def load_s3_file(key):
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / Path(key).name)
        s3.download_file(BUCKET, key, path)
        docs = load_file(path)
    for doc in docs:
        doc.metadata["source"] = f"s3://{BUCKET}/{key}"
    return docs


docs = load_s3_file("rag/products.csv")
print(docs[0].metadata)
assert docs[0].metadata == {"source": "s3://my-bucket/rag/products.csv", "row": 0}

# Exercise 11: load a whole S3 folder
# 1 text + 8 rows + 1 Word = 10. The picture is skipped.
header("Exercise 11")


def load_s3_folder(prefix):
    all_docs = []
    for key in list_keys(prefix):
        if Path(key).suffix not in LOADERS:
            print("skipped:", key)
            continue
        all_docs.extend(load_s3_file(key))
    return all_docs


all_docs = load_s3_folder("rag/")
print(len(all_docs), "documents")
assert len(all_docs) == 10
assert all(doc.metadata["source"].startswith("s3://my-bucket/rag/") for doc in all_docs)

print("\nAll checks passed.")
