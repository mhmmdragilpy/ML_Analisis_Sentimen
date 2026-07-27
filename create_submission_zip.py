import zipfile
import os

def build_zip():
    folder_path = os.path.dirname(__file__)
    zip_name = os.path.join(folder_path, "submission.zip")
    
    files_to_zip = [
        "notebook.ipynb",
        "scraping.py",
        "requirements.txt",
        "dataset_sentimen.csv"
    ]
    
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file in files_to_zip:
            full_path = os.path.join(folder_path, file)
            if os.path.exists(full_path):
                zipf.write(full_path, arcname=file)
                print(f"[ZIPPED] {file}")
            else:
                print(f"[WARNING] File {file} tidak ditemukan!")
                
    print(f"\n[SUCCESS] File submission.zip berhasil dibuat di: {zip_name}")

if __name__ == "__main__":
    build_zip()
