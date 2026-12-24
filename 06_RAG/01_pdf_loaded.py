from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    "/Users/marinovp/Documents/Coding/DataEngineering_in_AI/06_RAG/High Performance Python 3rd Edition.pdf"
)
docs = loader.load()

print(len(docs))
print(type(docs[0]))
print(docs[0].page_content[:11])
print(docs[0].metadata)
