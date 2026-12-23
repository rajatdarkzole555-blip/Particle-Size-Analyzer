import os
import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

# Approximate estimate of the coins. For that, we can use the Otsu's binarization.
'''
Here we read the image and convert it into gray scale & then finsd the cutoff (ret)
and then we can see the image through (imshow) and (show)
'''
img = cv.imread(os.path.join(os.path.dirname(__file__),'..','samples','water_coins.jpg'))
assert img is not None, "file could not be read, check with os.path.exists()"
gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
ret, thresh = cv.threshold(gray,0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
plt.imshow(thresh,cmap='gray')


'''
Now we need to remove any small white noises in the image. 
For that we can use morphological opening.
'''

# noise removal
kernel = np.ones((3,3),np.uint8)
opening = cv.morphologyEx(thresh,cv.MORPH_OPEN,kernel, iterations = 2)

# sure background area
sure_bg = cv.dilate(opening,kernel,iterations=3)

# Finding sure foreground area
dist_transform = cv.distanceTransform(opening,cv.DIST_L2,5)
ret, sure_fg = cv.threshold(dist_transform,0.7*dist_transform.max(),255,0)

# Finding unknown region
sure_fg = np.uint8(sure_fg)
unknown = cv.subtract(sure_bg,sure_fg)

'''PRINTING THE RESULT'''
plt.imshow(sure_fg,cmap='gray')

# Marker labelling
ret, markers = cv.connectedComponents(sure_fg)

# Add one to all labels so that sure background is not 0, but 1
markers = markers+1

# Now, mark the region of unknown with zero
markers[unknown==255] = 0

# Watershed function processes those markers to fill the regions
# and draws the exact boundaries between the coin shapes
markers = cv.watershed(img,markers)
img[markers == -1] = [0,255,0]

'''PRINTING THE RESULT'''
plt.imshow(img)
plt.show()