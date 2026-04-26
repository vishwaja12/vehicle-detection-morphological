# Vehicle Detection using Canny Edge Detection (alternative approach)

from PIL import Image
import cv2
import numpy as np
import time

start = time.time()

image_path = "image3.jpeg"
image = Image.open(image_path)
image = image.resize((450, 250))
image_arr = np.array(image)

grey = cv2.cvtColor(image_arr, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(grey, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)
dilated = cv2.dilate(edges, np.ones((3, 3)))

car_cascade_src = 'cars.xml'
car_cascade = cv2.CascadeClassifier(car_cascade_src)
cars = car_cascade.detectMultiScale(dilated, 1.1, 1)

cnt = 0
for (x, y, w, h) in cars:
    cv2.rectangle(image_arr, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cnt += 1
print(cnt, " cars found")

Image.fromarray(image_arr).show()

end = time.time()
print("Execution time: ", end - start)
