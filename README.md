# Handwritten Digit Recognition using CNN

## Project Overview

This project uses a Convolutional Neural Network (CNN) trained on the MNIST dataset to recognize handwritten digits (0–9). It includes an interactive Tkinter-based GUI that allows users to draw digits, upload images, or capture digits using a webcam for real-time prediction.

## Features

* CNN model built using TensorFlow and Keras
* Trained on 60,000 MNIST images
* Tested on 10,000 MNIST images
* Interactive Tkinter GUI
* Draw digits and predict instantly
* Upload digit images for prediction
* Webcam-based digit capture and recognition
* Real-time digit prediction

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* OpenCV
* Tkinter
* Pillow
* Matplotlib

## Model Performance

* Test Accuracy: 99%

## Project Structure

* mnist_digit_recognition.py → Model training and evaluation
* digit_gui.py → GUI application with drawing, image upload, and webcam support
* mnist_model.keras → Trained CNN model

## Future Improvements

* Enhanced preprocessing for uploaded and webcam-captured images
* Support for recognizing multiple digits in a single image
* Improved GUI design and user experience
* Deployment as a web application
