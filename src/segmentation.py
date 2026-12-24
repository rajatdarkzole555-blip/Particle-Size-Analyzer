import os
import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt
import pandas as pd

# Approximate estimate of the coins. For that, we can use the Otsu's binarization.
'''
Here we read the image and convert it into gray scale & then finsd the cutoff (ret)
and then we can see the image through (imshow) and (show)
'''
def cvseg(img, dist_ratio, light_bg=True):
    assert img is not None, "file could not be read"
    output = img.copy()
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    thresh_type = cv.THRESH_BINARY_INV if light_bg else cv.THRESH_BINARY
    ret, thresh = cv.threshold(gray, 0, 255, thresh_type + cv.THRESH_OTSU)
    '''
    Now we need to remove any small white noises in the image. 
    For that we can use morphological opening.
    '''
    # noise removal
    kernel = np.ones((3,3),np.uint8)
    opening = cv.morphologyEx(thresh,cv.MORPH_OPEN,kernel, iterations = 2)

    '''When a bright object has a small black pinhole or glare reflection inside it after thresholding, 
    cv.distanceTransform treats that black speck as background and drops the distance value to 0 right in the middle of the particle.
    That turns a solid disk into a "donut" shape, which usually causes Watershed to split one particle into pieces or drop its peak below dist_ratio. 
    Filling those holes before dilation and distance transform turns each particle back into a solid white blob.'''

    cs, hier = cv.findContours(opening, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hier is not None:
        for c, h in zip(cs, hier[0]):
            if h[3] != -1 and cv.contourArea(c) < 500:  # fill small holes only
                cv.drawContours(opening, [c], -1, 255, -1)
    # sure background area
    sure_bg = cv.dilate(opening,kernel,iterations=3)

    # Finding sure foreground area
    dist_transform = cv.distanceTransform(opening,cv.DIST_L2,5)
    ret, sure_fg = cv.threshold(dist_transform,dist_ratio*dist_transform.max(),255,0)

    # Finding unknown region
    sure_fg = np.uint8(sure_fg)
    unknown = cv.subtract(sure_bg,sure_fg)

    # Marker labelling
    ret, markers = cv.connectedComponents(sure_fg)

    # Add one to all labels so that sure background is not 0, but 1
    markers = markers+1

    # Now, mark the region of unknown with zero
    markers[unknown==255] = 0

    # Watershed function processes those markers to fill the regions
    # and draws the exact boundaries between the coin shapes
    markers = cv.watershed(img,markers)
    # Thicken the 1-pixel watershed lines and ignore the outer image frame
    boundary_mask = (markers == -1).astype(np.uint8)
    boundary_mask[[0, -1], :] = 0
    boundary_mask[:, [0, -1]] = 0
    thick_boundary = cv.dilate(boundary_mask, kernel, iterations=1)

    output[thick_boundary == 1] = [0, 0, 255]

    rows = []
    for label in np.unique(markers):
            if label <= 1:
                continue

            mask = np.uint8(markers == label) * 255
            area = int(cv.countNonZero(mask))
            if area < 20:
                continue

            eq_diameter = float(np.sqrt(4 * area / np.pi))
            x, y, w, h = cv.boundingRect(mask)
            aspect_ratio = round(w / h, 2) if h > 0 else 0.0

            rows.append({
                "ID": len(rows) + 1,
                "Area (px²)": area,
                "Eq Diameter (px)": round(eq_diameter, 2),
                "Width (px)": w,
                "Height (px)": h,
                "Aspect Ratio": aspect_ratio,
            })

    df = pd.DataFrame(rows)
    return output, df