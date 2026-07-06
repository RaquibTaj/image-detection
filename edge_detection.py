from PIL import Image
import os
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F_vision
import torch.nn.functional as F


image_path = os.path.join ("data", "tree.jpg")

img = Image.open(image_path)
img.show()

# Conver to grayscale, we dont care about the other channels
# This will be different with medical images tho
gray_img = img.convert('L')

to_tensor = T.ToTensor()
img_tensor = to_tensor(gray_img) 

# Convolution expects 4D 
img_batch = img_tensor.unsqueeze(0)  #add a fake dimension at index 0

# Applying Gaussian blur
blurred_batch = F_vision.gaussian_blur(img_batch, kernel_size=[21,21], sigma=[0.5,0.5])

# Sobel filter, tryingg the edge detection
sobel_x = torch.tensor([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)

sobel_y =  torch.tensor([[-1, -2, -1],
                       [-0, 0, 0],
                       [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

device = blurred_batch.device
sobel_x = sobel_x.to(device)
sobel_y = sobel_y.to(device)

grad_x = F.conv2d(blurred_batch, sobel_x, padding=1)
grad_y = F.conv2d(blurred_batch, sobel_y, padding=1)

edge_magnitude = torch.sqrt(grad_x**2 + grad_y**2)

print("Shape of the edge detected tensor: ", edge_magnitude.shape)

raw_edges_img = T.ToPILImage()(edge_magnitude.squeeze(0).cpu())
raw_edges_img.show()
