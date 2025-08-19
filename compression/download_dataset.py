# Download the zip file from Google Drive using gdown
import gdown
import zipfile
import os

# Replace with your Google Drive link (you can find this in the sharing link)
url = r'https://drive.google.com/uc?id=1LOM-2A1BSLaFjCY2EEK3DA2Lo37rNw-7'
output = '/workspace/amit/Rohit-CICPS/underwater/dataset/Dataset.zip'
gdown.download(url, output, quiet=False)


with zipfile.ZipFile(output, 'r') as zip_ref:
    zip_ref.extractall()

print('Files extracted.')
os.rename('/home/gpuuser2/gpuuser2_a/Rohit-CICPS/underwater-image/underwater_imagenet/trainA' , '/home/gpuuser2/gpuuser2_a/Rohit-CICPS/underwater-image/underwater_imagenet/train')
