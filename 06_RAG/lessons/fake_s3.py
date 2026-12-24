"""FakeS3: a pretend S3 for the exercises. You don't need to edit this file.

It has the same methods as the real client, boto3.client("s3"), but the "bucket" is
just a dict in memory. No AWS account, no cost. It starts with four objects:

    my-bucket
      rag/overview.txt     (a copy of TextLoaderFile.txt)
      rag/products.csv     (a copy of TextLoaderFile.csv)
      rag/handbook.docx    (a copy of TextLoaderFile.docx)
      rag/logo.png         (not a document: no loader can read it)
"""

from io import BytesIO
from pathlib import Path

CHAPTER = Path(__file__).parent.parent


class FakeS3:
    def __init__(self):
        self.objects = {
            "rag/overview.txt": (CHAPTER / "TextLoaderFile.txt").read_bytes(),
            "rag/products.csv": (CHAPTER / "TextLoaderFile.csv").read_bytes(),
            "rag/handbook.docx": (CHAPTER / "TextLoaderFile.docx").read_bytes(),
            "rag/logo.png": b"not really a picture",
        }

    def _check(self, bucket, key):
        if bucket != "my-bucket":
            raise ValueError(f"NoSuchBucket: {bucket}")
        if key not in self.objects:
            raise ValueError(f"NoSuchKey: {key}")

    def list_objects_v2(self, Bucket, Prefix=""):
        keys = sorted(key for key in self.objects if key.startswith(Prefix))
        if not keys:
            return {"KeyCount": 0}  # like real S3: no "Contents" when nothing matches
        contents = [{"Key": key, "Size": len(self.objects[key])} for key in keys]
        return {"KeyCount": len(keys), "Contents": contents}

    def get_object(self, Bucket, Key):
        self._check(Bucket, Key)
        return {"Body": BytesIO(self.objects[Key])}

    def download_file(self, Bucket, Key, Filename):
        self._check(Bucket, Key)
        Path(Filename).write_bytes(self.objects[Key])
