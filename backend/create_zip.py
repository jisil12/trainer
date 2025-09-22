# create_zip.py
import shutil
import os

# --- Configuration ---
# The name of the folder you want to zip
folder_to_zip = 'bert-tiny-local'

# The desired name for your output zip file (without the .zip)
output_filename = 'bert-tiny-local'
# -------------------

# Check if the folder actually exists
if not os.path.isdir(folder_to_zip):
    print(f"Error: Folder '{folder_to_zip}' not found.")
    print("Please run the 'download_bert_tiny.py' script first.")
else:
    print(f"Zipping the folder: '{folder_to_zip}'...")

    # Use shutil to create the zip archive
    shutil.make_archive(output_filename, 'zip', folder_to_zip)

    print("\n✅ Zip file created successfully!")
    print(f"Your file is ready: {output_filename}.zip")