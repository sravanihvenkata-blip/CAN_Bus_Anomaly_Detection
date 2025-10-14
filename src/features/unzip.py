
import zipfile
import sys

def unzip_file(zip_path, extract_to):
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Successfully extracted {zip_path} to {extract_to}")
    except zipfile.BadZipFile:
        print(f"Error: {zip_path} is a bad zip file.")
    except FileNotFoundError:
        print(f"Error: {zip_path} not found.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python unzip.py <zip_path> <extract_to>")
        sys.exit(1)
    
    zip_path = sys.argv[1]
    extract_to = sys.argv[2]
    unzip_file(zip_path, extract_to)
