from PIL import Image
import os
import torch
import torchvision.transforms as T


image_path = os.path.join ("data", "tree.jpg")

img = Image.open(image_path)

# Conver to grayscale, we dont care about the other channels
# This will be different with medical images tho
gray_img = img.convert('L')

to_tensor = T.ToTensor()
img_tensor = to_tensor(gray_img) 

# Convolution expects 4D 
img_batch = img_tensor.unsqueeze(0)  #add a fake dimension at index 0

print("Image Tensor Shape:", img_batch.shape) 
