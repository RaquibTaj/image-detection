from PIL import Image
import os


image_path = os.path.join ("data", "tree.jpg")

img = Image.open(image_path)

img.show()
