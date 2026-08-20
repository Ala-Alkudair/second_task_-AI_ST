# OpenCV Examples — How This Code Works

This project (`openCV.ipynb`) is a small collection of OpenCV examples, each in
its own notebook cell. Below is a step-by-step explanation of what each part
of the code does.

## 0. Setup

```python
pip install opencv-python
```

Installs the `opencv-python` package, which gives us the `cv2` module used
in every example below.

---

## 1. Displaying an Image

```python
import cv2

img = cv2.imread("Cat.jpg")
cv2.imshow("Cat", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
```

**Step by step:**
1. `cv2.imread("Cat.jpg")` loads the image file from disk into memory as a
   NumPy array (height x width x 3 color channels, in **BGR** order —
   OpenCV uses Blue-Green-Red, not RGB).
2. `cv2.imshow("Cat", img)` opens a window titled `"Cat"` and displays the
   image in it.
3. `cv2.waitKey(0)` pauses the program and waits indefinitely (`0`) until a
   key is pressed. Without this, the window would flash and close instantly.
4. `cv2.destroyAllWindows()` closes all OpenCV windows once a key is pressed.

---

## 2. Converting Color Spaces (BGR to Grayscale)

```python
import cv2

img = cv2.imread("Cat.jpg")
RGB_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("image", RGB_img)

cv2.waitKey(0)
cv2.destroyAllWindows()
```

**Step by step:**
1. The image is loaded the same way as before.
2. `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` converts the image from BGR color
   to a single-channel **grayscale** image (each pixel becomes one brightness
   value instead of three color values).
   > Note: the variable is named `RGB_img`, but the conversion flag
   > (`COLOR_BGR2GRAY`) actually produces a **grayscale** image, not RGB —
   > the name is just misleading, not the behavior.
3. The grayscale image is displayed and the window waits for a key press,
   same as example 1.

Grayscale conversion is a very common preprocessing step because many
detection algorithms (like the face detector below) work on brightness
patterns, not color.

---

## 3. Cat Face and Eye Detection (Haar Cascades)

```python
import cv2

cat_face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalcatface.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

img = cv2.imread("Cat.jpg")
if img is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = cat_face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60))
print("Faces:", len(faces))

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=3, minSize=(15, 15))
    print("Eyes:", len(eyes))

    for (ex, ey, ew, eh) in eyes:
        if ey > h * 0.6:
            continue
        cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

cv2.imshow("Cat Eye Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

This example detects a cat's face, then looks for eyes *inside* that face.

**Step by step:**

1. **Load the classifiers.**
   `cv2.CascadeClassifier(...)` loads a pretrained **Haar Cascade** model — a
   classic machine-learning model trained to recognize a specific shape
   pattern (a cat face, or an eye). `cv2.data.haarcascades` points to the
   folder where OpenCV ships these `.xml` model files.

2. **Load the image and guard against missing files.**
   `cv2.imread` returns `None` if the file doesn't exist or can't be read, so
   the code checks `if img is None` and exits early with a message instead of
   crashing later on `None`.

3. **Convert to grayscale.**
   Haar cascades operate on grayscale intensity, so `gray` is computed once
   and reused for all detection calls.

4. **Detect the cat face.**
   `cat_face.detectMultiScale(gray, ...)` scans the image at multiple scales
   and returns a list of rectangles `(x, y, w, h)` where a cat face was
   found.
   - `scaleFactor=1.1` — how much the image is shrunk at each scan step
     (smaller = more thorough but slower).
   - `minNeighbors=3` — how many overlapping detections are required to
     confirm a real match (higher = fewer false positives).
   - `minSize=(60, 60)` — ignore any detected region smaller than 60x60
     pixels.

5. **For each detected face:**
   - Draw a blue rectangle (`(255, 0, 0)` in BGR) around the face on the
     original color image.
   - Crop out that face region twice:
     - `roi_gray` — the grayscale crop, used as input for eye detection.
     - `roi_color` — the color crop, which is a **view** into `img` (not a
       copy), so drawing on `roi_color` draws directly onto the original
       image.

6. **Detect eyes within the face region only.**
   `eye_cascade.detectMultiScale(roi_gray, ...)` searches only inside the
   cropped face — this is much faster and more accurate than searching the
   whole image, since eyes are guaranteed to appear inside a face region.

7. **Filter out false positives in the lower face.**
   `if ey > h * 0.6: continue` skips any "eye" detected in the bottom 40% of
   the face box (eyes should be in the upper part of a face; anything found
   near the mouth/chin area is treated as a false detection and skipped).

8. **Draw the eyes** as green rectangles (`(0, 255, 0)`) directly on
   `roi_color`, which — since it's a view, not a copy — updates `img` in
   place.

9. **Show the result** with both the face and eye rectangles drawn on it,
   and wait for a key press before closing.

---

## 4. Color Detection (HSV Color Segmentation)

```python
import cv2
import numpy as np

img = cv2.imread("object.jpg")
if img is None:
    print("Image not found!")
    exit()

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

colors = {
    "Red":    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    "Green":  [((36, 80, 60), (89, 255, 255))],
    "Blue":   [((90, 80, 60), (128, 255, 255))],
    "Yellow": [((20, 100, 100), (35, 255, 255))],
}

draw_colors = {
    "Red": (0, 0, 255),
    "Green": (0, 255, 0),
    "Blue": (255, 0, 0),
    "Yellow": (0, 255, 255),
}

for name, ranges in colors.items():
    mask = None
    for lower, upper in ranges:
        part = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = part if mask is None else cv2.bitwise_or(mask, part)

    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        area = cv2.contourArea(c)
        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(img, (x, y), (x + w, y + h), draw_colors[name], 2)
        cv2.putText(img, name, (x, max(y - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, draw_colors[name], 2)
        print(name, "detected at", x, y, w, h)

cv2.imshow("Color Recognition", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

This example finds and labels blobs of **Red, Green, Blue, and Yellow** in an
image, without any machine-learning model — it's pure color-range filtering.

**Step by step:**

1. **Load the image**, with the same `None` check as before.

2. **Convert BGR to HSV.**
   `cv2.cvtColor(img, cv2.COLOR_BGR2HSV)` converts the image to the **HSV**
   color space (Hue, Saturation, Value). HSV is used instead of BGR/RGB
   because it separates *color* (Hue) from *brightness* (Value), making it
   much easier to say "give me everything that's red" regardless of
   lighting/shading. In OpenCV, Hue ranges from 0-179 (not 0-360).

3. **Define HSV ranges per color** in the `colors` dictionary. Each entry is
   a list of `(lower, upper)` HSV bound pairs:
   - Most colors (Green, Blue, Yellow) need only **one** range.
   - **Red** needs **two** ranges (`0-10` and `170-180`) because red sits at
     both ends of the Hue wheel — hue wraps around like a circle, and red is
     right at the wrap point.

4. **For each color name, build a mask:**
   - `cv2.inRange(hsv, lower, upper)` produces a binary (black/white) mask:
     white (255) where the pixel's HSV falls inside the range, black (0)
     elsewhere.
   - If a color has multiple ranges (i.e. Red), the masks are combined with
     `cv2.bitwise_or`, so a pixel matching *either* range counts.

5. **Clean up the mask with morphology:**
   - `cv2.erode(mask, None, iterations=2)` shrinks white regions, wiping out
     tiny noise specks.
   - `cv2.dilate(mask, None, iterations=2)` grows the remaining white regions
     back to close small gaps/holes.
   - Together, erode-then-dilate ("opening") removes small false-positive
     dots while keeping real, larger blobs intact.

6. **Find contours (blob outlines).**
   `cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` finds
   the outline of each separate white blob in the mask:
   - `RETR_EXTERNAL` — only outer contours (ignore holes inside a blob).
   - `CHAIN_APPROX_SIMPLE` — compress the contour points (e.g. store a
     rectangle as 4 corner points instead of every pixel along its edge).

7. **Filter out tiny blobs and draw the rest.**
   For each contour found:
   - `cv2.contourArea(c)` computes its area in pixels; anything under `500`
     pixels is skipped as noise.
   - `cv2.boundingRect(c)` gets the smallest upright rectangle `(x, y, w, h)`
     enclosing the blob.
   - `cv2.rectangle(...)` draws that rectangle on the original color image,
     using the matching color from `draw_colors`.
   - `cv2.putText(...)` writes the color's name just above the rectangle
     (`y - 10`, clamped to `0` so it doesn't go off-screen for objects at the
     very top of the image).
   - The detection is also printed to the console: name, position, and size.

8. **Show the final image** with all detected color blobs boxed and labeled,
   waiting for a key press before closing.

> Note: this cell expects a file named `object.jpg` in the project folder.
> If that file doesn't exist, `img` will be `None` and the code prints
> `"Image not found!"` and exits — make sure to add an `object.jpg` image
> (or change the filename in `cv2.imread(...)`) before running this cell.

---

## Files in this project

| File | Purpose |
|---|---|
| `openCV.ipynb` | The notebook containing all four examples above |
| `Cat.jpg` | Sample image used in examples 1-3 |
| `object.jpg` | Sample image used in example 4 (color detection) |

> **Note:** The Haar cascade models (`haarcascade_frontalcatface.xml`,
> `haarcascade_eye.xml`) are not shipped in this repo. Example 3 loads them
> directly from OpenCV's own installed data folder via
> `cv2.data.haarcascades`, so no local `.xml` files are needed.

## Requirements

```bash
pip install opencv-python numpy
```
