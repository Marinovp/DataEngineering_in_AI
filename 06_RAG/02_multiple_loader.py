from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
)
from pathlib import Path

FOLDER = Path(__file__).parent


def multiple_loader():
    loaders_info = [
        {
            "name": "PDF Loader",
            "loader": PyPDFLoader,
            "file": str(FOLDER / "High Performance Python 3rd Edition.pdf"),
            "description": "PDF Loader",
        },
        {
            "name": "Text Loader",
            "loader": TextLoader,
            "file": str(FOLDER / "TextLoaderFile.txt"),
            "description": "Text File type loader",
        },
        {
            "name": "CSV Loader",
            "loader": CSVLoader,
            "file": str(FOLDER / "TextLoaderFile.csv"),
            "description": "CSV loader",
        },
        {
            "name": "Word Loader",
            "loader": UnstructuredWordDocumentLoader,
            "file": str(FOLDER / "TextLoaderFile.docx"),
            "description": "Word document loader",
        },
    ]

    all_documents = []

    for loader_info in loaders_info:
        print(f"\n Processing data with {loader_info['name']}")
        print(f"file:{loader_info['file']}")
        print(f"Use case: {loader_info['description']}")

        try:
            loader = loader_info["loader"](loader_info["file"])
            docs = loader.load()
            print(f"Loaded {len(docs)} documents")

            if docs:
                sample_content = (
                    docs[0].page_content[:150] + "..."
                    if len(docs[0].page_content) > 150
                    else docs[0].page_content
                )
                print(f"Sample: {sample_content}")
            all_documents.extend(docs)
        except Exception as e:
            print(f"Error {e}")

    print(f"\n Total: {len(all_documents)} documents loaded from multiple file types")
    return all_documents


documents = multiple_loader()
