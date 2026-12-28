from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import warnings

# Ingest Data

file_path  = "../datasets/policy_number_2001.pdf"

loader = PyPDFLoader(file_path)

docs = loader.load()
#print(docs)

# Text Splitting 

# text = """ When hypocrisy and unrighteousness reach their peak on Earth, 
# the arrival of the Supreme God, who is the creator of the entire universe and is 
# seated on a mighty throne millions and trillions of miles away from Earth, is also certain."""

#loader = PyPDFLoader('../data/dl-curriculum.pdf')
#docs = loader.load( )

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 50,
    chunk_overlap = 5
    
) 

chunks  = splitter.split_documents(docs)
print(f"*********************************** {len(chunks)} ************************" )
print(chunks)

# TRy to use JSON structure






















# from pypdf import PdfReader
# from io import BytesIO

# def extract_pdf_text(uploaded_file):

#     pdf_reader = PdfReader(BytesIO(uploaded_file.getvalue()))

#     extracted_text = ""

#     for page in pdf_reader.pages:
#         text = page.extract_text() or ""
#         extracted_text += text + "\n"

#     return extracted_text




# warnings.filterwarnings("ignore", category=DeprecationWarning)

# #loader = PyPDFLoader('../data/books')
# loader = DirectoryLoader (
#     path = '../data/books',
#     glob = 'Building Machine Learning Systems with Python - Second Edition.pdf',
#     loader_cls=PyPDFLoader
# )
# docs = loader.lazy_load()

# for documents in docs:
#     print(documents.metadata)

# print(len(docs))
# print(docs.page_content)
# print(docs.metadata)


