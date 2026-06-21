import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageDraw, ImageOps, ImageTk
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

# Load trained model
import os

model_path = os.path.join(
    os.path.dirname(__file__),
    "mnist_model.keras"
)

model = tf.keras.models.load_model(model_path)

uploaded_image = None

# Create window
root = tk.Tk()
root.title("Digit Recognition AI")

canvas_width = 280
canvas_height = 280

canvas = tk.Canvas(
    root,
    width=canvas_width,
    height=canvas_height,
    bg="black"
)

canvas.pack()

# Create image for drawing
image = Image.new("L", (canvas_width, canvas_height), color=0)
draw = ImageDraw.Draw(image)


# Draw on canvas
def paint(event):
    x1 = event.x - 8
    y1 = event.y - 8
    x2 = event.x + 8
    y2 = event.y + 8

    canvas.create_oval(
        x1, y1, x2, y2,
        fill="white",
        outline="white"
    )

    draw.ellipse(
        [x1, y1, x2, y2],
        fill=255
    )

canvas.bind("<B1-Motion>", paint)

#upload digit
def upload_image():
    global uploaded_image

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg")
        ]
    )

    if file_path:

        uploaded_image = Image.open(
            file_path
        ).convert("L")

        uploaded_image = uploaded_image.resize(
            (canvas_width, canvas_height)
        )

        photo = ImageTk.PhotoImage(uploaded_image)

        canvas.delete("all")

        canvas.image = photo

        canvas.create_image(
            0,
            0,
            image=photo,
            anchor="nw"
        )

        result_label.config(
            text="Image Loaded Successfully"
        )

# Predict digit
def predict_digit():

    global uploaded_image

    if uploaded_image is not None:

        img = uploaded_image.convert("L")

        # Remove paper background
        img = img.point(
            lambda p: 255 if p < 150 else 0
        )

        # Make digit white and background black
        img = ImageOps.invert(img)

        bbox = img.getbbox()

        if bbox:
            img = img.crop(bbox)

            img = img.resize(
                (20, 20),
                Image.LANCZOS
            )

            new_img = Image.new(
                "L",
                (28, 28),
                0
            )

            new_img.paste(
                img,
                (4, 4)
            )

            img = new_img

    else:

        img = image.resize(
        (28, 28),
        Image.LANCZOS
        )
    #img = ImageOps.invert(img)

    gray = np.array(img)

    gray = cv2.GaussianBlur(
    gray,
    (5, 5),
    0
    )

    _, img_array = cv2.threshold(
        gray,
        100,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Find digit area
    coords = cv2.findNonZero(img_array)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)

        digit = img_array[y:y+h, x:x+w]

        digit = cv2.resize(
            digit,
            (20, 20)
        )

        new_img = np.zeros(
            (28, 28),
            dtype=np.uint8
        )

        new_img[4:24, 4:24] = digit

        img_array = new_img

    plt.imshow(img_array.reshape(28, 28), cmap="gray")
    plt.title("Image Sent to Model")
    plt.show()

    img_array = img_array / 255.0

    img_array = img_array.reshape(
        1, 28, 28
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    digit = np.argmax(prediction[0])

    confidence = np.max(prediction[0]) * 100

    # Top 3 predictions
    top3 = prediction[0].argsort()[-3:][::-1]

    result_text = (
    f"Prediction: {digit} ({confidence:.2f}%)\n\n"
    f"2nd: {top3[1]} ({prediction[0][top3[1]]*100:.2f}%)\n"
    f"3rd: {top3[2]} ({prediction[0][top3[2]]*100:.2f}%)"
    )

    result_label.config(text=result_text)

def open_webcam():
    global uploaded_image

    cap = cv2.VideoCapture(0)

    window_name = "Webcam"

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1)

        # SPACE = Capture
        if key == 32:

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            uploaded_image = Image.fromarray(frame)

            print("Image Captured!")

            cap.release()
            cv2.destroyAllWindows()

            predict_digit()

            return

        # ESC = Exit
        if key == 27:
            break

        # X button
        if cv2.getWindowProperty(
            window_name,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
# Clear canvas
def clear_canvas():

    global uploaded_image

    uploaded_image = None

    draw.rectangle(
        [0, 0, canvas_width, canvas_height],
        fill=0
    )

    result_label.config(
        text="Draw a digit"
    )

upload_btn = tk.Button(
    root,
    text="Upload Image",
    command=upload_image
)

upload_btn.pack()
# Buttons
predict_btn = tk.Button(
    root,
    text="Predict",
    command=predict_digit
)

predict_btn.pack()

webcam_btn = tk.Button(
    root,
    text="Webcam",
    command=open_webcam
)

webcam_btn.pack()

clear_btn = tk.Button(
    root,
    text="Clear",
    command=clear_canvas
)

clear_btn.pack()

result_label = tk.Label(
    root,
    text="Draw a digit",
    font=("Arial", 14)
)

result_label.pack()

root.mainloop()