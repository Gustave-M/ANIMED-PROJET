import nibabel as nib
import os

im_folder = "./chaos-data"

files = os.listdir(im_folder)

result = {}
for file in files:
    if file.endswith('.gz'):
        img = os.path.join(im_folder, file)
        img_loaded = nib.load(img)
        data = img_loaded.get_fdata()
        result[file] = data.shape
print(result)
