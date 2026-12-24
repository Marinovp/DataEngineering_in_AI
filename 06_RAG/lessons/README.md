# Learning path: loading documents for RAG (files 01–02, plus S3)

This guide reviews what the source files in this chapter do, explains how they
connect, and gives you a practice order. Chapter 05 taught you how a model remembers a
*conversation*. RAG (retrieval-augmented generation) lets it answer from your *files*.
This chapter is the first step: getting those files into Python.

```text
[LOAD] -> split -> embed -> store -> retrieve -> answer
 you are here
```

There are two sets of exercises:

- `practice.py` runs offline and free. The S3 part uses a pretend S3.
- `live_practice.py` uses your real AWS account and a real bucket.

## Before you begin

You should be comfortable with lists, dicts, `for` loops, and the dict of chains from
chapter 04, Stage 6.

**The one idea to keep in mind: every loader returns the same thing, a list of
Documents.** The files are different, but what comes out always has the same shape:

```text
overview.txt  -> TextLoader                     ─┐
products.csv  -> CSVLoader                      ─┤
handbook.docx -> UnstructuredWordDocumentLoader ─┼─> [Document, Document, ...]
book.pdf      -> PyPDFLoader                    ─┘
```

New terms in this chapter:

- **Document:** a piece of text (`page_content`) plus facts about it (`metadata`).
- **Metadata:** a dict that says where the text came from, such as the file or page.
- **Loader:** reads one kind of file and returns Documents.
- **S3:** Amazon's file storage in the cloud.
- **Bucket:** the top-level container in S3. Its name is unique.
- **Key:** the full name of a file in a bucket, such as `rag/products.csv`.
- **Prefix:** the start of a key, such as `rag/`. It works like a folder.
- **`boto3`:** the Python package for AWS. `boto3.client("s3")` is your connection.
- **`FakeS3`:** a pretend client for the exercises, with the same method names.

## Five lines to tattoo

If you remember nothing else, remember these. Say them aloud before each session.

1. **A Document is text plus metadata.**
2. **`load()` always returns a list, so collect with `extend`.**
3. **PDF: one per page. CSV: one per row. Text and Word: one per file.**
4. **S3 to loader: download, load, fix the source.**
5. **No source, no trust: always know where a text came from.**

## Summary of the source files

| File | What the code does | What to remember |
| --- | --- | --- |
| [01_pdf_loaded.py](../01_pdf_loaded.py) | Loads a 524-page PDF and prints the first page's text and metadata. | One Document per page. |
| [02_multiple_loader.py](../02_multiple_loader.py) | Loops over four loaders and collects everything in one list. | Different loaders, same result. 534 documents in total. |
| `03_s3_loader.py` | You will write this one yourself after Stage 6. | S3 adds a download before the loader. |

One small thing to improve as you review:

- **01, line 4:** the path is written out in full, so it works only on your computer.
  Use `Path(__file__).parent`, as you did in 02.

## Setup and how to use this guide

From the repository root:

```bash
source langchains/bin/activate
cd 06_RAG
```

Practice and solutions:

```bash
python lessons/practice.py
python lessons/solutions.py
python lessons/live_practice.py     # uses your AWS account
python lessons/live_solutions.py    # uses your AWS account
```

Work on one exercise at a time. Many say **GUESS FIRST**: write your guess down before
you run the code. Being wrong and finding out why is what makes it stick.

Replace each `TODO` print with your code, then paste the check from this guide below
it. `assert` means "stop with an error if this is false", so no output means it passed.

## Stage 1: What is a Document? (file 01)

**Goal:** explain the two parts of a Document.

Read [01_pdf_loaded.py](../01_pdf_loaded.py). The last two lines print the two parts:

```python
docs[0].page_content   # the text of page 1
docs[0].metadata       # {"source": "...pdf", "page": 0, "total_pages": 524, ...}
```

Why keep metadata? When your RAG app answers "You can return it within 30 days", the
user will ask "who says so?". The metadata is how you answer.

**Practice:** Exercise 1. Check:

```python
assert doc.page_content == "Returns are accepted within 30 days."
assert doc.metadata == {"source": "policy.txt"}
```

**Before moving on, explain without looking:** What are the two parts of a Document?
Which part would you show the user as proof?

## Stage 2: One file, how many Documents? (files 01 and 02)

**Goal:** predict how many Documents each loader returns.

Every loader works in the same two steps:

```python
loader = CSVLoader("products.csv")   # remembers the path, reads nothing yet
docs = loader.load()                 # reads the file, returns a list
```

| Loader | One Document per | Extra metadata |
| --- | --- | --- |
| `TextLoader` | file | none, only `source` |
| `UnstructuredWordDocumentLoader` | file | none, only `source` |
| `CSVLoader` | row | `row` |
| `PyPDFLoader` | page | `page`, `total_pages` and more |

`load()` reads everything into memory. `lazy_load()` hands over one Document at a time,
and `next(...)` takes the first one. That helps when a file is very big.

**Practice:** Exercises 2, 3 and 4. Checks:

```python
# Exercise 2
assert len(text_docs) == 1
assert len(word_docs) == 1
assert text_docs[0].metadata["source"] == TXT

# Exercise 3
assert len(csv_docs) == 8
assert "name: Ethiopia Yirgacheffe" in csv_docs[0].page_content
assert csv_docs[0].metadata["row"] == 0

# Exercise 4
assert first_page.metadata["page"] == 0
assert first_page.metadata["total_pages"] == 524
```

**Before moving on, explain without looking:** Why does a CSV with 9 lines give 8
Documents? Which page of the PDF has `page: 4`?

## Stage 3: Many files, one list (file 02)

**Goal:** load any file with one function.

Read [02_multiple_loader.py](../02_multiple_loader.py). Two lines do the real work:

```python
loader = loader_info["loader"](loader_info["file"])   # build the loader from its class
all_documents.extend(docs)                            # add the Documents to one list
```

`extend` and `append` look alike but give different results:

```text
all = []    docs = [A, B]

all.append(docs)  ->  [[A, B]]    1 item: a list inside a list
all.extend(docs)  ->  [A, B]      2 items: the documents
```

File 02 names the loader for each file. In Exercise 6 you let the file extension choose:

```text
"products.csv" -> .suffix -> ".csv" -> LOADERS[".csv"] -> CSVLoader
```

**Practice:** the bug in Exercise 5, then Exercise 6. Checks:

```python
# Exercise 5
assert len(all_docs) == 9

# Exercise 6
assert len(load_file(CSV)) == 8
assert len(load_file(DOCX)) == 1
```

**Before moving on, explain without looking:** Why did the buggy version say 2? In
`LOADERS`, why is it `CSVLoader` and not `CSVLoader()`?

## Stage 4: Look inside S3 (new)

**Goal:** list the files in a bucket and read one.

S3 has no real folders. It's like one big dict, where each key is a file's full name:

```text
s3://my-bucket/rag/products.csv
     └bucket─┘ └──── key ─────┘
               └prefix: "rag/"
```

You need three methods in this chapter:

| Method | What it does | Use it for |
| --- | --- | --- |
| `s3.list_objects_v2(Bucket=..., Prefix=...)` | lists the files | finding out what is there |
| `s3.get_object(Bucket=..., Key=...)` | reads a file into memory | plain text |
| `s3.download_file(bucket, key, path)` | saves a file to your disk | everything that needs a loader |

`get_object` gives you bytes, so there is one more step to get text:

```text
response["Body"].read() -> b"Northwind..." (bytes) -> .decode("utf-8") -> "Northwind..." (str)
```

**Practice:** Exercises 7 and 8. Checks:

```python
# Exercise 7
assert len(list_keys("rag/")) == 4
assert list_keys("nothing-here/") == []

# Exercise 8
assert type(raw) is bytes
assert doc.page_content.startswith("Northwind Coffee Roasters")
assert doc.metadata["source"] == "s3://my-bucket/rag/overview.txt"
```

**Before moving on, explain without looking:** What is the difference between a bucket,
a key and a prefix? Why couldn't you use `.decode("utf-8")` on the Word file?

## Stage 5: From S3 to Documents (new)

**Goal:** use the loaders you already know on files that live in S3.

The loaders read files from your disk, not from S3. So put the file on your disk first,
for a moment:

```text
S3 -> download_file -> temporary folder -> load_file -> Documents -> fix the source
                       (deleted after use)
```

```python
with tempfile.TemporaryDirectory() as folder:   # makes a folder
    ...                                         # download and load in here
# the folder is deleted here, but `docs` is still in memory
```

**Practice:** Exercises 9 and 10. Checks:

```python
# Exercise 9
assert len(docs) == 8
assert docs[0].metadata["source"] == path
assert not Path(path).exists()

# Exercise 10
assert docs[0].metadata == {"source": "s3://my-bucket/rag/products.csv", "row": 0}
```

**Before moving on, explain without looking:** What was wrong with the source in
Exercise 9? Why must `load_file(path)` be inside the `with` block?

## Stage 6: A whole S3 folder (new)

**Goal:** put everything together.

`load_s3_folder` needs nothing new. It joins the functions you already wrote:

```text
load_s3_folder("rag/")
  └─ list_keys("rag/")            Exercise 7: which files?
       └─ load_s3_file(key)       Exercise 10: download, load, fix the source
            └─ load_file(path)    Exercise 6: which loader?
```

Real buckets contain files you didn't expect. Skip those, but print their names, so you
know what is missing.

**Practice:** Exercise 11. Check:

```python
assert len(all_docs) == 10
assert all(doc.metadata["source"].startswith("s3://my-bucket/rag/") for doc in all_docs)
```

**Before moving on, explain without looking:** Where do the 10 Documents come from? What
would happen with `logo.png` if you didn't skip it?

## Stage 7: Real S3 (live)

**Goal:** run the same functions on a real bucket.

### Set up S3 (once)

1. Install the package, with the virtual environment active:

   ```bash
   pip install "boto3[crt]"
   ```

   The `[crt]` part lets boto3 use the sign-in from `aws login`.

2. Check that you are signed in. This should print your account number:

   ```bash
   aws sts get-caller-identity
   ```

   If it doesn't, run `aws login` or `aws configure`.

3. Create a bucket, or use a test bucket you already have. The name must be unique
   across AWS:

   ```bash
   aws s3 mb s3://choose-a-unique-name
   ```

4. Add its name to `.env`, without `s3://`:

   ```text
   S3_BUCKET="choose-a-unique-name"
   ```

**Never write AWS keys in your code.** boto3 finds your sign-in by itself. The three test
files are tiny, so the cost is close to zero.

### Practise

**Practice:** Live 1 to Live 5 in `live_practice.py`. Paste in your functions from
`practice.py`. They work without changes, because only this line is different:

```python
s3 = FakeS3()              # practice
s3 = boto3.client("s3")    # real
```

Live 4 tries LangChain's shortcut, `S3FileLoader`:

| | Your `load_s3_file` | `S3FileLoader` |
| --- | --- | --- |
| Lines of code | about 8 | 1 |
| Sets the `s3://` source | you do it | yes |
| Uses `CSVLoader` and `PyPDFLoader` | yes | no, it uses `unstructured` for everything |
| One Document per row or page | yes | no |
| Needs extra packages | no | yes, for CSV and PDF |

**Before moving on, explain without looking:** When is `S3FileLoader` good enough? When
is your own function better?

**Then write your own `03_s3_loader.py`** in the chapter folder. It should load every
document under a prefix in your bucket, and print a sample of each, like file 02.

## Which tool should you use?

| Situation | Use |
| --- | --- |
| A file on your computer | the loader for that type |
| A `.txt` file in S3 | `get_object` and `.decode("utf-8")` |
| A CSV or PDF in S3 | download, then the loader for that type |
| Only Word or text files in S3 | `S3FileLoader` |

**Practice without code.** For each one, say which tool you would use, and how many
Documents you would get:

1. A 12-page PDF contract in S3.
2. A CSV on your laptop, with a header and 200 rows.
3. A `notes.txt` file in S3.
4. An S3 folder with two Word files and one `.zip`.

## Make it stick: short reviews over the next week

Try from memory first, then check the guide.

| When | What to do | How to check |
| --- | --- | --- |
| First session | Stages 1–2 and Exercises 1–4. | Say the five tattoo lines aloud. |
| Next day | Write the five lines from memory. Then do Stage 3. | Draw `append` and `extend` on paper. |
| Following session | Stages 4–5 and Exercises 7–10. | Draw the "S3 to Documents" line from memory. |
| Two days later | Rebuild `load_s3_file` without looking. Then do Stage 6. | The Exercise 10 check passes. |
| Three days later | Stage 7: Live 1–5. Write `03_s3_loader.py`. | Every source starts with `s3://`. |
| One week later | Do the independent task below without copying. | Use its checklist. |

### Independent task: a pipeline runbook loader

Build a loader for the documents a data team keeps in S3.

1. Write three small files yourself: `runbook.txt` (what to do when a pipeline fails),
   `pipelines.csv` (name, owner and schedule for 4 pipelines) and `notes.md`.
2. Upload them to `runbooks/` in your bucket.
3. Load the folder into one list. Markdown is plain text, so add `".md"` to `LOADERS`.
4. Add `doc.metadata["team"] = "data"` to every Document.
5. Write `find(word)`: print the source of every Document whose text contains the word.

You are done when:

- You get 6 Documents: 1 + 4 + 1.
- `find` with a pipeline's name prints an `s3://` source.
- You changed one line, not the function, to support Markdown.
- You deleted the test files from your bucket.

`find` is a very simple version of the "retrieve" step you will meet later in RAG.

## Quick self-check answers: open after attempting the questions

<details>
<summary>Compare your explanations</summary>

- **Stage 1:** `page_content` and `metadata`. You would show the metadata, because it
  says where the text came from.
- **Stage 2:** The first line is the header, which isn't a row of data. `page: 4` is the
  fifth page, because counting starts at 0.
- **Stage 3:** `append` added two lists, so the length was 2. `CSVLoader` is the class
  itself. `CSVLoader()` would try to build a loader right away, without a path, and fail.
- **Stage 4:** The bucket is the container, the key is a file's full name, and the prefix
  is the start of a key. A Word file isn't plain text. It's a zip file, so decoding it
  fails.
- **Stage 5:** It pointed to a temporary file that had already been deleted. `load_file`
  must be inside the block because the file is gone after it.
- **Stage 6:** 1 text file + 8 CSV rows + 1 Word file. `LOADERS[".png"]` would raise a
  `KeyError`.
- **Stage 7:** `S3FileLoader` is fine for text and Word files. Your own function is better
  for CSV and PDF, where you want one Document per row or page.
- **Which tool:** 1. Download, then `PyPDFLoader`: 12. 2. `CSVLoader`: 200. 3.
  `get_object`: 1. 4. `S3FileLoader` for each Word file, or your own function: 2, with the
  `.zip` skipped.

</details>

## Reference

| Code | What it does | Contacts AWS? |
| --- | --- | --- |
| `Document(page_content=..., metadata={...})` | builds a Document by hand | No |
| `CSVLoader(path).load()` | reads a file into a list of Documents | No |
| `next(loader.lazy_load())` | reads only the first Document | No |
| `Path(path).suffix` / `Path(path).name` | the extension / the file name | No |
| `boto3.client("s3")` | sets up the connection | No |
| `s3.list_objects_v2(Bucket=..., Prefix=...)` | lists files, at most 1,000 per call | Yes |
| `s3.get_object(Bucket=..., Key=...)["Body"].read()` | reads a file as bytes | Yes |
| `s3.download_file(bucket, key, path)` | saves a file to disk | Yes |
| `s3.upload_file(path, bucket, key)` | sends a file to S3 | Yes |
| `s3.delete_object(Bucket=..., Key=...)` | deletes a file | Yes |
| `S3FileLoader(bucket, key).load()` | downloads and loads in one step | Yes |

Common issues:

- `File path ... is not a valid file or url`: a relative path, run from another folder.
  Use `Path(__file__).parent`.
- `KeyError: 'Contents'`: no file matches the prefix. Use `.get("Contents", [])`.
- `Unable to locate credentials`: you aren't signed in to AWS. See "Set up S3".
- `NoSuchBucket`: check `S3_BUCKET` in `.env`. It must not start with `s3://`.
- An error about `Bucket` being `None`: `S3_BUCKET` is missing from `.env`.
- `AccessDenied`: you are signed in, but not allowed to use this bucket.
- `404 Not Found` from `download_file`: the key is wrong. Keys are case-sensitive.
- `partition_csv() is not available`: `S3FileLoader` was used on a CSV. Use your own
  `load_s3_file`.
