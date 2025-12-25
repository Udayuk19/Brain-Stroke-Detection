"""Advanced image preprocessing utilities for CT images.

Functions:
- load_image(path) -> np.ndarray (grayscale float32)
- resize_image(img, size) -> resized image
- normalize(img) -> zero-mean unit-std
- equalize_hist(img) -> histogram equalized
- crop_brain_stroke(image) -> cropped brain region
- advanced_preprocess(path) -> fully preprocessed image

This module provides a complete, self-contained implementation for CT image preprocessing.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple
import imutils
import os

# Set random seed for deterministic behavior
np.random.seed(42)

# Try to import pydicom for DICOM support
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False
    apply_voi_lut = None
    pydicom = None
    print("Warning: pydicom not available. DICOM support will be limited.")

def load_image(path: str) -> np.ndarray:
    """Load an image from disk and return a grayscale float32 array in range [0,1].

    Supports both DICOM and standard image formats (PNG, JPG, etc.).
    If the image is color, returns a HxWx3 array (float32 0..1).
    """
    # Check if it's a DICOM file
    if DICOM_AVAILABLE and (path.lower().endswith('.dcm') or path.lower().endswith('.dicom')):
        return load_dicom_image(path)
    else:
        return load_standard_image(path)

def load_dicom_image(path: str) -> np.ndarray:
    """Load a DICOM image and return as a grayscale float32 array in range [0,1]."""
    if not DICOM_AVAILABLE or pydicom is None:
        raise ImportError("pydicom is not available for DICOM image loading")
    
    # Read DICOM file with force=True to handle files with issues
    dicom = pydicom.dcmread(path, force=True)
    
    # Handle pixel data manually to avoid int16 overflow issues and reshape errors
    try:
        # Try to get pixel array directly first
        img = dicom.pixel_array
    except Exception:
        # If direct access fails, handle pixel data manually
        # This addresses both the "Python integer 32768 out of bounds for int16" error 
        # and reshape errors
        pixel_data = getattr(dicom, 'PixelData', None)
        if pixel_data is None:
            raise Exception("No pixel data found in DICOM file")
        
        # Get image dimensions
        rows = getattr(dicom, 'Rows', 0)
        cols = getattr(dicom, 'Columns', 0)
        if rows == 0 or cols == 0:
            # Try to infer dimensions from the pixel data size
            bits_allocated = getattr(dicom, 'BitsAllocated', 16)
            bytes_per_pixel = bits_allocated // 8
            total_pixels = len(pixel_data) // bytes_per_pixel
            
            # Try common CT scan dimensions
            common_dimensions = [
                (512, 512),   # 262,144 pixels
                (256, 256),   # 65,536 pixels
                (1024, 1024), # 1,048,576 pixels
                (512, 256),   # 131,072 pixels
                (256, 512),   # 131,072 pixels
                (768, 768),   # 589,824 pixels
                (384, 384),   # 147,456 pixels
                (640, 480),   # 307,200 pixels
                (800, 600),   # 480,000 pixels
            ]
            
            # Find the dimension that best matches our data
            best_match = None
            best_diff = float('inf')
            
            for r, c in common_dimensions:
                expected_pixels = r * c
                diff = abs(expected_pixels - total_pixels)
                if diff < best_diff:
                    best_diff = diff
                    best_match = (r, c)
            
            if best_match and best_diff < total_pixels * 0.1:  # Within 10% tolerance
                rows, cols = best_match
                print(f"Inferred dimensions: {rows}x{cols} (diff: {best_diff} pixels)")
            else:
                # Try to find factors that make sense
                import math
                sqrt_pixels = int(math.sqrt(total_pixels))
                # Check nearby perfect squares
                candidates = [sqrt_pixels, sqrt_pixels - 1, sqrt_pixels + 1, sqrt_pixels - 2, sqrt_pixels + 2]
                for candidate in candidates:
                    if candidate > 0 and abs(candidate * candidate - total_pixels) < best_diff:
                        best_diff = abs(candidate * candidate - total_pixels)
                        best_match = (candidate, candidate)
                
                if best_match:
                    rows, cols = best_match
                else:
                    raise Exception(f"Cannot determine image dimensions from pixel data size: {len(pixel_data)} bytes for {bits_allocated}-bit data")
        
        # Get bit allocation info
        bits_allocated = getattr(dicom, 'BitsAllocated', 16)
        pixel_representation = getattr(dicom, 'PixelRepresentation', 0)  # 0=unsigned, 1=signed
        
        # Calculate expected data size
        expected_pixels = rows * cols
        bytes_per_pixel = bits_allocated // 8
        expected_bytes = expected_pixels * bytes_per_pixel
        
        # Handle case where we have insufficient data by padding or truncating
        if len(pixel_data) < expected_bytes:
            print(f"Warning: Insufficient pixel data. Expected {expected_bytes} bytes, got {len(pixel_data)} bytes. Attempting to handle gracefully.")
            # Pad with zeros if we have some data
            if len(pixel_data) > 0:
                # Create a new buffer with the expected size
                padded_data = bytearray(expected_bytes)
                padded_data[:len(pixel_data)] = pixel_data
                pixel_data = bytes(padded_data)
            else:
                raise Exception(f"Insufficient pixel data: expected {expected_bytes} bytes, got {len(pixel_data)} bytes")
        elif len(pixel_data) > expected_bytes:
            print(f"Warning: Excess pixel data. Expected {expected_bytes} bytes, got {len(pixel_data)} bytes. Truncating.")
            # Truncate to expected size
            pixel_data = pixel_data[:expected_bytes]
        
        # Read pixel data based on bit allocation to avoid overflow
        if bits_allocated == 8:
            img = np.frombuffer(pixel_data[:expected_bytes], dtype=np.uint8)
        elif bits_allocated == 16:
            if pixel_representation == 0:  # Unsigned
                # Read as uint16 and immediately convert to int32 to prevent overflow
                img = np.frombuffer(pixel_data[:expected_bytes], dtype=np.uint16)
                img = img.astype(np.int32)  # Convert immediately to avoid overflow
            else:  # Signed
                # Read as int16 and convert to int32
                img = np.frombuffer(pixel_data[:expected_bytes], dtype=np.int16)
                img = img.astype(np.int32)
        elif bits_allocated == 32:
            if pixel_representation == 0:  # Unsigned
                img = np.frombuffer(pixel_data[:expected_bytes], dtype=np.uint32)
                img = img.astype(np.int64)  # Convert to int64
            else:  # Signed
                img = np.frombuffer(pixel_data[:expected_bytes], dtype=np.int32)
                img = img.astype(np.int64)
        else:
            # For other bit allocations, fall back to default method
            img = dicom.pixel_array
        
        # Reshape the image data
        try:
            img = img.reshape((rows, cols))
        except ValueError as e:
            # If reshaping fails, try to handle gracefully
            raise Exception(f"Cannot reshape pixel data to ({rows}, {cols}): {str(e)}")
    
    # Apply VOI LUT only if it's safe (for smaller data types)
    if hasattr(img, 'dtype') and img.dtype in [np.uint8, np.int8, np.uint16, np.int16]:
        try:
            if apply_voi_lut is not None:
                img = apply_voi_lut(img, dicom)
        except:
            pass  # Continue with raw pixel data if VOI LUT fails
    
    # Ensure we're working with a safe data type
    if hasattr(img, 'dtype'):
        if img.dtype == np.uint16:
            img = img.astype(np.int32)
        elif img.dtype == np.int16:
            img = img.astype(np.int32)
        elif img.dtype == np.uint32:
            img = img.astype(np.int64)
        elif img.dtype == np.int32:
            img = img.astype(np.int64)
    
    # Convert to float32 for processing
    img = img.astype(np.float32)
    
    # Normalize to 0-1 range
    img_min = img.min()
    img_max = img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = np.zeros_like(img)
    
    # Return image (2D for grayscale, 3D if already has channels)
    if len(img.shape) == 2 or len(img.shape) == 3:
        return img
    else:
        return img


def load_standard_image(path: str) -> np.ndarray:
    """Load a standard image (PNG, JPG, etc.) and return as float32 array in range [0,1]."""
    img = Image.open(path)
    # preserve color if present
    if img.mode in ("RGB", "RGBA"):
        img = img.convert("RGB")
        arr = np.asarray(img).astype(np.float32) / 255.0
    else:
        img = img.convert("L")
        arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def is_brain_ct_scan(image: np.ndarray) -> bool:
    """Check if the image is likely a brain CT scan.
    
    This function performs advanced validation to ensure the image
    has characteristics of a brain CT scan.
    """
    try:
        # Convert to grayscale if needed
        if image.ndim == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        
        # Get image dimensions
        h, w = gray.shape
        
        # Check if image is too small
        if h < 100 or w < 100:
            return False
            
        # Check image dimensions - brain CT scans are typically square or nearly square
        aspect_ratio = w / h
        if aspect_ratio < 0.5 or aspect_ratio > 2.0:
            return False
            
        # Check for characteristic intensity distribution of brain CT scans
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Brain CT scans typically have mean intensity in a specific range
        # and not too high contrast (std)
        if mean_intensity < 20 or mean_intensity > 220:
            return False
            
        if std_intensity < 5 or std_intensity > 120:
            return False
            
        # Check for presence of skull-like structures using edge detection
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)
        edge_density = np.sum(edges > 0) / (h * w)
        
        # Brain CT scans should have some edge density from skull and brain structures
        if edge_density < 0.005 or edge_density > 0.4:
            return False
            
        # Check for circular/oval structures (skull shape)
        # Apply HoughCircles to detect circular shapes
        circles = cv2.HoughCircles(
            blurred, 
            cv2.HOUGH_GRADIENT, 
            dp=1.2, 
            minDist=min(h, w) // 4,
            param1=50, 
            param2=30, 
            minRadius=min(h, w) // 8, 
            maxRadius=min(h, w) // 2
        )
        
        # Brain CT scans often have a roughly circular skull outline
        # If we can't detect any circles, it might not be a brain CT
        if circles is None:
            # As a fallback, check for overall image structure
            # Brain CT scans have a characteristic dark background with bright center
            center_h, center_w = h // 2, w // 2
            center_region = gray[center_h-h//4:center_h+h//4, center_w-w//4:center_w+w//4]
            outer_region = gray[::h//10, ::w//10]  # Sample outer regions
            
            center_mean = np.mean(center_region)
            outer_mean = np.mean(outer_region)
            
            # Brain CT scans typically have brighter center (brain) than outer regions (background)
            if center_mean < outer_mean * 0.8:
                return False
        
        # Check for text or logo patterns that would indicate non-medical images
        # Look for straight horizontal/vertical lines that are common in logos/text
        kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
        kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
        
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_horizontal)
        vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_vertical)
        
        line_density = (np.sum(horizontal_lines > 0) + np.sum(vertical_lines > 0)) / (h * w)
        
        # Logos and text often have high line density
        if line_density > 0.1:
            return False
            
        # If all checks pass, it's likely a brain CT scan
        return True
    except Exception as e:
        # If any error occurs during validation, assume it's not a brain CT scan
        print(f"Error in brain CT scan validation: {e}")
        return False


def resize_image(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize image to (width, height) using OpenCV."""
    resized = cv2.resize(img, dsize=(size[0], size[1]), interpolation=cv2.INTER_LINEAR)
    return resized


def normalize(img: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std normalize. If std is 0, returns zeros."""
    mean = img.mean()
    std = img.std()
    if std < 1e-6:
        return img - mean
    return (img - mean) / std


def equalize_hist(img: np.ndarray) -> np.ndarray:
    """Perform histogram equalization (expects image in [0,1]).

    Works for grayscale or color images (applies CLAHE per-channel or on luminance).
    """
    arr = np.clip(img, 0, 1)
    if arr.ndim == 2:
        u8 = (arr * 255).astype(np.uint8)
        eq = cv2.equalizeHist(u8)
        return eq.astype(np.float32) / 255.0

    # color image: convert to LAB and apply CLAHE on L channel
    lab = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    rgb = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float32) / 255.0


def crop_brain_stroke(image: np.ndarray) -> np.ndarray:
    """Crop brain region from CT scan using advanced segmentation techniques.
    
    This is a complete, self-contained implementation for brain region cropping.
    """
    # Convert to grayscale if needed
    if image.ndim == 3:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (image * 255).astype(np.uint8)
    
    # Apply Gaussian blur
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Threshold the image
    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    
    # Apply morphological operations with proper kernel
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=2)
    thresh = cv2.dilate(thresh, kernel, iterations=2)
    
    # Find contours
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    # If no contours found, return original image
    if not cnts:
        return image
    
    # Find the largest contour
    c = max(cnts, key=cv2.contourArea)
    
    # Find extreme points
    ext_left = tuple(c[c[:, :, 0].argmin()][0])
    ext_right = tuple(c[c[:, :, 0].argmax()][0])
    ext_top = tuple(c[c[:, :, 1].argmin()][0])
    ext_bot = tuple(c[c[:, :, 1].argmax()][0])
    
    # Crop the image
    cropped = image[ext_top[1]:ext_bot[1], ext_left[0]:ext_right[0]]
    
    # If cropping failed, return original image
    if cropped.size == 0:
        return image
        
    return cropped


def advanced_preprocess(path: str, target_size=(224, 224)) -> np.ndarray:
    """Advanced preprocessing pipeline: load, crop brain region, histogram equalize, resize, normalize.
    
    This is a complete, self-contained preprocessing pipeline.
    """
    # Load image
    img = load_image(path)
    
    # Crop brain region
    img = crop_brain_stroke(img)
    
    # Apply histogram equalization
    img = equalize_hist(img)
    
    # Resize to target size
    img = resize_image(img, target_size)
    
    # Normalize
    img = normalize(img)
    
    return img


def preprocess_for_classification(path: str) -> np.ndarray:
    """Preprocessing pipeline optimized for the 5-class brain_stroke.h5 classification model.
    
    This function prepares images for the VGG19-based classifier that expects 250x250 input.
    """
    # Load image
    img = load_image(path)
    
    # Apply histogram equalization
    img = equalize_hist(img)
    
    # Resize to 250x250 for classification model
    img = resize_image(img, (250, 250))
    
    # Normalize
    img = normalize(img)
    
    return img


def preprocess_for_segmentation(path: str) -> np.ndarray:
    """Preprocessing pipeline optimized for the unet_segmentation.pth segmentation model.
    
    This function prepares images for the U-Net model that expects 224x224 input.
    """
    # Load image
    img = load_image(path)
    
    # Apply histogram equalization
    img = equalize_hist(img)
    
    # Resize to 224x224 for segmentation model
    img = resize_image(img, (224, 224))
    
    # Normalize
    img = normalize(img)
    
    return img


def preprocess_for_model(path: str, target_size=(224, 224)) -> np.ndarray:
    """Full pipeline: load, histogram equalize, resize, normalize.

    Returns float32 array shaped (H,W) or (C,H,W) depending on model expectation.
    """
    img = load_image(path)
    img = equalize_hist(img)
    img = resize_image(img, target_size)
    img = normalize(img)
    # if grayscale, keep HxW, else HxWx3
    return img


def preprocess_for_both_models(path: str) -> tuple:
    """Generate preprocessed images for both classification (250x250) and segmentation (224x224) models.
    
    Returns a tuple of (classification_img, segmentation_img)
    """
    # Classification preprocessing (250x250)
    class_img = preprocess_for_classification(path)
    
    # Segmentation preprocessing (224x224)
    seg_img = preprocess_for_segmentation(path)
    
    return class_img, seg_img