import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

# Load MNIST Dataset
(X_train, y_train), (X_test, y_test) = datasets.mnist.load_data()

print("Training Images:", X_train.shape)
print("Testing Images:", X_test.shape)

# Normalize data
X_train = X_train / 255.0
X_test = X_test / 255.0

# Build CNN Model
model = models.Sequential([
    tf.keras.Input(shape=(28, 28)),
    layers.Reshape((28, 28, 1)),
    
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),

    layers.Dropout(0.3),

    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=15
)

# Evaluate Model
test_loss, test_acc = model.evaluate(X_test, y_test)

predictions = model.predict(X_test)

import numpy as np

predicted_digit = np.argmax(predictions[0])
confidence = np.max(predictions[0]) * 100

print("Actual Digit:", y_test[0])
print("Predicted Digit:", predicted_digit)
print(f"Confidence: {confidence:.2f}%")


import os

model_path = os.path.join(
    os.path.dirname(__file__),
    "mnist_model.keras"
)

model.save(model_path)

print("Saved at:", model_path)
print("Model saved successfully!")

#show sample image
plt.imshow(X_test[0], cmap="gray")
plt.title(
    f"Actual: {y_test[0]} | Predicted: {predicted_digit}"
)
plt.show()

