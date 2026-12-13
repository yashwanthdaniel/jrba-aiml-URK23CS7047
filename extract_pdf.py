
import fitz
import os

pdf_path = r"C:\Users\YASHWANTH DANIEL\Downloads\JRBA_Section2_AIML_Developer.pdf"
doc = fitz.open(pdf_path)

os.makedirs("starter_files", exist_ok=True)

for name in doc.embfile_names():
    data = doc.embfile_get(name)

    with open(os.path.join("starter_files", name), "wb") as f:
        f.write(data)

    print("Extracted:", name)

print("Extraction completed!")
