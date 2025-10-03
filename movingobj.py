import cv2
import time
import imutils
import numpy as np

# -----------------------------
# Settings (tweak for sensitivity)
# -----------------------------
CAM_INDEX = 0            # camera index
WIDTH = 500              # resize width (same as yours)
BLUR_KSIZE = (21, 21)    # gaussian blur kernel (odd numbers)
THRESH_VAL = 25          # threshold for binary motion map
AREA = 500               # minimum contour area (lower -> more sensitive)
ALPHA = 0.02             # running avg weight (lower -> slower background update -> more sensitive to tiny/slow motion)

# -----------------------------
# 1. Initialize camera
# -----------------------------
cam = cv2.VideoCapture(CAM_INDEX)
time.sleep(1)

# -----------------------------
# 2. Variables
# -----------------------------
firstFrame = None    # will hold the running average (float image)
avgFrame = None      # running average image (float32)
area = AREA

# -----------------------------
# 3. Infinite loop for video stream
# -----------------------------
while True:
    # Capture frame-by-frame from camera
    ret, img = cam.read()
    if not ret or img is None:
        # if frame not grabbed, skip this iteration
        continue

    text = "Normal"   # Default status message

    # Resize (same width you used)
    img = imutils.resize(img, width=WIDTH)

    # Convert to grayscale
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian Blur to reduce high-frequency noise
    gaussianImg = cv2.GaussianBlur(grayImg, BLUR_KSIZE, 0)

    # -----------------------------
    # 4. Initialize running-average background
    # -----------------------------
    if avgFrame is None:
        # store as float32 for accumulateWeighted
        avgFrame = gaussianImg.astype("float32")
        # Also keep a reference copy for difference (uint8)
        firstFrame = cv2.convertScaleAbs(avgFrame)
        # go to next frame
        continue

    # -----------------------------
    # 5. Update running average and compute difference
    # -----------------------------
    # Update the running average background using a small alpha so background adapts slowly
    cv2.accumulateWeighted(gaussianImg, avgFrame, ALPHA)

    # Convert the running average to uint8 for absdiff
    firstFrame = cv2.convertScaleAbs(avgFrame)

    # Difference between current background estimate and current frame
    imgDiff = cv2.absdiff(firstFrame, gaussianImg)

    # -----------------------------
    # 6. Threshold and dilate to get motion regions
    # -----------------------------
    # Convert difference to binary image: > THRESH_VAL becomes 255
    _, threshImg = cv2.threshold(imgDiff, THRESH_VAL, 255, cv2.THRESH_BINARY)

    # Fill small holes and connect regions
    threshImg = cv2.dilate(threshImg, None, iterations=2)

    # -----------------------------
    # 7. Find contours and filter by area
    # -----------------------------
    cnts = cv2.findContours(threshImg.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    for c in cnts:
        # Ignore small contours (noise, shadows)
        if cv2.contourArea(c) < area:
            continue

        # Get bounding box around contour
        (x, y, w, h) = cv2.boundingRect(c)

        # Draw green rectangle on the original frame
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Update text status
        text = "Moving Object detected"

    # -----------------------------
    # 8. Display status and feed (same as yours)
    # -----------------------------
    print(text)

    cv2.putText(img, text, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imshow("Camera Feed", img)
    cv2.imshow("Thresh", threshImg)   # helpful to tune sensitivity; remove if you don't want extra window

    # -----------------------------
    # 9. Exit condition
    # -----------------------------
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):   # Press 'q' to quit
        break
    # Optional quick reset of background (press 'r')
    if key == ord("r"):
        avgFrame = None
        firstFrame = None
        print("Background reset")

# -----------------------------
# 10. Cleanup
# -----------------------------
cam.release()
cv2.destroyAllWindows()
