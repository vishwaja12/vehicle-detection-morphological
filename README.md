# Vehicle Detection via Morphological Image Processing

Vehicle detection and counting system using morphological image processing techniques on road security camera footage.

## Overview

This project applies noise removal, erosion, dilation, opening, and closing operations to reliably isolate and count vehicles across varying image conditions — without reliance on pre-trained deep learning models.

## Files

- `final.py` — Main detection script using morphological operations (Gaussian blur → dilation → morphological closing → cascade detection)
- `imp1.py` — Alternative approach using Canny edge detection for comparison
- `cars.xml` — Haar cascade classifier for vehicle detection

## Tech Stack

- Python, OpenCV, NumPy, PIL
- Morphological image processing (erosion, dilation, opening, closing)
- Haar cascade classifiers

## Course

Digital Image Processing — MPSTME NMIMS (2023)
