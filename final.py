# Vehicle Detection using Morphological Image Processing

from PIL import Image
import cv2
import numpy as np
import time

start = time.time()

image_path = "image6.jpg"
image = Image.open(image_path)
image = image.resize((450, 250))
image_arr = np.array(image)

grey = cv2.cvtColor(image_arr, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(grey, (5, 5), 0)
dilated = cv2.dilate(blur, np.ones((3, 3)))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
closing = cv2.morphologyEx(blur, cv2.MORPH_OPEN, kernel)

car_cascade_src = 'cars.xml'
car_cascade = cv2.CascadeClassifier(car_cascade_src)
cars = car_cascade.detectMultiScale(closing, 1.1, 1)

cnt = 0
for (x, y, w, h) in cars:
    cv2.rectangle(image_arr, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cnt += 1
print(cnt, " cars found")

Image.fromarray(image_arr).show()

end = time.time()
print("Execution time: ", end - start)
