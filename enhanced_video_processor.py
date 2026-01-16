#!/usr/bin/env python3
"""
Enhanced Video 3D Gradient Processor

This module provides advanced video processing capabilities with comprehensive
image filtering options before gradient computation. Features include:

- Multiple derivative filters (∂x, ∂y, ∂xy, second derivatives)
- Sobel operators (X, Y, combined)
- Contrast and exposure adjustment
- Gaussian noise addition
- Bilateral filtering
- Black/white pixel composite imaging
- Comprehensive morphological operations
- Advanced noise normalization
"""

import cv2
import numpy as np
import os
import sys
import time
import threading
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import ndimage
from scipy.ndimage import gaussian_filter

# GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("CUDA GPU acceleration available")
except ImportError:
    GPU_AVAILABLE = False
    print("CuPy not found. Using CPU processing only")

def detect_cone_peaks(gradient: np.ndarray,
                      peak_percentile: float = 99.0,
                      max_peaks: int = 150,
                      neighborhood: int = 5,
                      min_radius_px: float = 0.0,
                      max_radius_px: float = 1000000.0):
    neighborhood = int(neighborhood)
    if neighborhood < 3:
        neighborhood = 3
    if neighborhood % 2 == 0:
        neighborhood += 1

    g = gradient.astype(np.float32)
    threshold = float(np.percentile(g, float(peak_percentile)))
    local_max = g == ndimage.maximum_filter(g, size=neighborhood, mode='nearest')
    candidates = local_max & (g >= threshold)
    if not np.any(candidates):
        return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)

    coords = np.argwhere(candidates).astype(np.int32)

    kernel = np.ones((neighborhood, neighborhood), dtype=np.float32)
    density = ndimage.convolve(candidates.astype(np.float32), kernel, mode='nearest')
    score = density * g
    scores = score[candidates].astype(np.float32)

    above = g >= threshold
    dist = ndimage.distance_transform_edt(~above).astype(np.float32)
    radii = dist[coords[:, 0], coords[:, 1]]

    min_r = float(min_radius_px)
    max_r = float(max_radius_px)
    keep = (radii >= min_r) & (radii <= max_r)
    coords = coords[keep]
    radii = radii[keep]
    scores = scores[keep]

    if coords.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=np.float32)

    max_peaks = int(max_peaks)
    if max_peaks < 1:
        max_peaks = 1

    if coords.shape[0] > max_peaks:
        top_idx = np.argpartition(scores, -max_peaks)[-max_peaks:]
        coords = coords[top_idx]
        radii = radii[top_idx]

    return coords, radii

def cluster_peak_coords_to_boxes(coords: np.ndarray,
                                image_shape: Tuple[int, int],
                                cluster_distance_px: int = 10):
    h, w = int(image_shape[0]), int(image_shape[1])
    if coords is None or coords.size == 0:
        return []

    k = int(cluster_distance_px)
    if k < 1:
        k = 1
    if k % 2 == 0:
        k += 1

    mask = np.zeros((h, w), dtype=bool)
    mask[coords[:, 0], coords[:, 1]] = True

    structure = np.ones((k, k), dtype=bool)
    dilated = ndimage.binary_dilation(mask, structure=structure)
    labels, n = ndimage.label(dilated)

    boxes = []
    pad = k
    for lab in range(1, int(n) + 1):
        in_lab = labels[coords[:, 0], coords[:, 1]] == lab
        if not np.any(in_lab):
            continue
        peaks = coords[in_lab]
        y0 = int(np.min(peaks[:, 0]))
        y1 = int(np.max(peaks[:, 0]))
        x0 = int(np.min(peaks[:, 1]))
        x1 = int(np.max(peaks[:, 1]))

        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(w - 1, x1 + pad)
        y1 = min(h - 1, y1 + pad)

        boxes.append((x0, y0, x1, y1))

    return boxes

class ImageFilterProcessor:
    """Advanced image filtering pipeline with comprehensive filter options"""
    
    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu and GPU_AVAILABLE
        
    def apply_derivative_x(self, image: np.ndarray) -> np.ndarray:
        """Apply first derivative with respect to X"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Sobel X derivative
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        return np.abs(grad_x).astype(np.uint8)
    
    def apply_derivative_y(self, image: np.ndarray) -> np.ndarray:
        """Apply first derivative with respect to Y"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Sobel Y derivative
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        return np.abs(grad_y).astype(np.uint8)
    
    def apply_derivative_xy(self, image: np.ndarray) -> np.ndarray:
        """Apply mixed derivative dx/dy"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # First derivative in X, then in Y
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_xy = cv2.Sobel(grad_x, cv2.CV_64F, 0, 1, ksize=3)
        return np.abs(grad_xy).astype(np.uint8)
    
    def apply_second_derivative_xy(self, image: np.ndarray) -> np.ndarray:
        """Apply second mixed derivative d²x/dy²"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Second derivative using Laplacian
        laplacian = cv2.Laplacian(image, cv2.CV_64F, ksize=3)
        return np.abs(laplacian).astype(np.uint8)
    
    def apply_sobel_x(self, image: np.ndarray) -> np.ndarray:
        """Apply Sobel X operator"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        return np.abs(sobel_x).astype(np.uint8)
    
    def apply_sobel_y(self, image: np.ndarray) -> np.ndarray:
        """Apply Sobel Y operator"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        return np.abs(sobel_y).astype(np.uint8)
    
    def apply_sobel_combined(self, image: np.ndarray) -> np.ndarray:
        """Apply combined Sobel operators (magnitude)"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
        return sobel_combined.astype(np.uint8)
    
    def apply_contrast_filter(self, image: np.ndarray, alpha: float = 1.5) -> np.ndarray:
        """Apply contrast adjustment"""
        # Convert to float for processing
        img_float = image.astype(np.float32)
        
        # Apply contrast: new_pixel = alpha * (old_pixel - 128) + 128
        contrasted = alpha * (img_float - 128) + 128
        
        # Clip values to valid range
        contrasted = np.clip(contrasted, 0, 255)
        return contrasted.astype(np.uint8)
    
    def apply_exposure_filter(self, image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
        """Apply exposure/gamma correction"""
        # Normalize to 0-1 range
        img_normalized = image.astype(np.float32) / 255.0
        
        # Apply gamma correction
        corrected = np.power(img_normalized, gamma)
        
        # Convert back to 0-255 range
        return (corrected * 255).astype(np.uint8)
    
    def apply_gaussian_noise(self, image: np.ndarray, mean: float = 0, std: float = 25) -> np.ndarray:
        """Add Gaussian noise to image"""
        noise = np.random.normal(mean, std, image.shape)
        noisy_image = image.astype(np.float32) + noise
        
        # Clip to valid range
        noisy_image = np.clip(noisy_image, 0, 255)
        return noisy_image.astype(np.uint8)
    
    def apply_bilateral_filter(self, image: np.ndarray, d: int = 9, 
                             sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """Apply bilateral filter for noise reduction while preserving edges"""
        if len(image.shape) == 3:
            # Apply to each channel separately
            filtered = np.zeros_like(image)
            for i in range(3):
                filtered[:, :, i] = cv2.bilateralFilter(image[:, :, i], d, sigma_color, sigma_space)
            return filtered
        else:
            return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    def create_bw_composite(self, image: np.ndarray, threshold: int = 128) -> np.ndarray:
        """Create composite from black and white pixels only"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Create binary mask
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        
        # Create composite: original image where pixels are pure black or white
        composite = np.zeros_like(image)
        
        if len(image.shape) == 3:
            # For color images
            white_mask = binary == 255
            black_mask = binary == 0
            
            composite[white_mask] = image[white_mask]
            composite[black_mask] = image[black_mask]
        else:
            # For grayscale images
            composite = binary
        
        return composite
    
    # === COMPREHENSIVE FILTER METHODS FROM IMAGE_VIDEO_FILTER_GUI ===
    
    def apply_gaussian_blur(self, image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """Apply Gaussian blur filter"""
        ksize = int(6 * sigma + 1)
        if ksize % 2 == 0:
            ksize += 1
        return cv2.GaussianBlur(image, (ksize, ksize), sigma)
    
    def apply_salt_pepper_noise(self, image: np.ndarray, amount: float = 0.05) -> np.ndarray:
        """Add salt and pepper noise"""
        result = image.copy()
        noise = np.random.random(result.shape[:2])
        result[noise < amount/2] = 0
        result[noise > 1 - amount/2] = 255
        return result
    
    def apply_laplacian(self, image: np.ndarray) -> np.ndarray:
        """Apply Laplacian derivative"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return np.abs(laplacian).astype(np.uint8)
    
    def apply_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Apply heatmap colormap"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return cv2.applyColorMap(gray, cv2.COLORMAP_HOT)
    
    def apply_jet_colormap(self, image: np.ndarray) -> np.ndarray:
        """Apply jet colormap"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    
    def apply_black_white_threshold(self, image: np.ndarray, threshold: int = 127) -> np.ndarray:
        """Apply black and white threshold"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR) if len(image.shape) == 3 else bw
    
    def apply_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return image
    
    def apply_inverted(self, image: np.ndarray) -> np.ndarray:
        """Invert image colors"""
        return 255 - image
    
    def apply_white_only(self, image: np.ndarray, threshold: int = 200) -> np.ndarray:
        """Extract only white/bright regions"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        _, white_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return cv2.bitwise_and(image, image, mask=white_mask)
    
    def apply_black_only(self, image: np.ndarray, threshold: int = 55) -> np.ndarray:
        """Extract only black/dark regions"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        _, black_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        return cv2.bitwise_and(image, image, mask=black_mask)
    
    def apply_black_to_white_replacement(self, image: np.ndarray, threshold: int = 50) -> np.ndarray:
        """Replace black pixels with white based on threshold"""
        result = image.copy()
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        dark_mask = gray <= threshold
        
        if len(image.shape) == 3:
            result[dark_mask] = [255, 255, 255]
        else:
            result[dark_mask] = 255
            
        return result
    
    def apply_morphological_erosion(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply morphological erosion"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(gray, kernel, iterations=1)
        return cv2.cvtColor(eroded, cv2.COLOR_GRAY2BGR) if len(image.shape) == 3 else eroded
    
    def apply_morphological_dilation(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply morphological dilation"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        dilated = cv2.dilate(gray, kernel, iterations=1)
        return cv2.cvtColor(dilated, cv2.COLOR_GRAY2BGR) if len(image.shape) == 3 else dilated
    
    def apply_morphological_opening(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply morphological opening"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        return cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR) if len(image.shape) == 3 else opened
    
    def apply_morphological_closing(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply morphological closing"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        return cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR) if len(image.shape) == 3 else closed
    
    def estimate_noise_level(self, image: np.ndarray) -> float:
        """Estimate noise level using Laplacian variance method"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise_variance = np.var(laplacian)
        noise_level = min(noise_variance / 500.0, 1.0)
        return noise_level
    
    def add_noise_to_match_level(self, image: np.ndarray, target_noise_level: float, noise_type: str = "gaussian") -> np.ndarray:
        """Add various types of noise to match target noise level"""
        if target_noise_level <= 0:
            return image
            
        noise_strength = target_noise_level * 25.0
        
        if noise_type == "gaussian":
            noise = np.random.normal(0, noise_strength, image.shape)
            noisy_image = image.astype(np.float32) + noise.astype(np.float32)
            
        elif noise_type == "uniform":
            noise = np.random.uniform(-noise_strength, noise_strength, image.shape)
            noisy_image = image.astype(np.float32) + noise.astype(np.float32)
            
        elif noise_type == "salt_pepper":
            noisy_image = image.copy().astype(np.float32)
            salt_coords = np.random.random(image.shape[:2]) < (target_noise_level * 0.1)
            noisy_image[salt_coords] = 255
            pepper_coords = np.random.random(image.shape[:2]) < (target_noise_level * 0.1)
            noisy_image[pepper_coords] = 0
            
        elif noise_type == "poisson":
            scaled = image / 255.0 * noise_strength * 10
            noisy_scaled = np.random.poisson(scaled)
            noisy_image = (noisy_scaled / (noise_strength * 10) * 255.0).astype(np.float32)
            
        elif noise_type == "speckle":
            noise = np.random.normal(0, noise_strength * 0.1, image.shape)
            noisy_image = image.astype(np.float32) * (1 + noise.astype(np.float32) / 255.0)
            
        elif noise_type == "impulse":
            noisy_image = image.copy().astype(np.float32)
            impulse_coords = np.random.random(image.shape[:2]) < (target_noise_level * 0.05)
            impulse_values = np.random.choice([0, 255], size=np.sum(impulse_coords))
            if len(image.shape) == 3:
                for c in range(image.shape[2]):
                    noisy_image[impulse_coords, c] = impulse_values
            else:
                noisy_image[impulse_coords] = impulse_values
        else:
            # Default to Gaussian
            noise = np.random.normal(0, noise_strength, image.shape)
            noisy_image = image.astype(np.float32) + noise.astype(np.float32)
        
        return np.clip(noisy_image, 0, 255).astype(np.uint8)
    
    def composite_images(self, images: list, operation: str = "add") -> np.ndarray:
        """Combine multiple images using specified operation"""
        if not images:
            return None
        if len(images) == 1:
            return images[0]
            
        result = images[0].astype(np.float64)
        
        for img in images[1:]:
            img_float = img.astype(np.float64)
            
            if operation == "add":
                result = cv2.add(result, img_float)
            elif operation == "subtract":
                result = cv2.subtract(result, img_float)
            elif operation == "multiply":
                result = cv2.multiply(result, img_float) / 255.0
            elif operation == "divide":
                result = cv2.divide(result, img_float + 1e-7) * 255.0
            elif operation == "max":
                result = np.maximum(result, img_float)
            elif operation == "min":
                result = np.minimum(result, img_float)
            elif operation == "screen":
                result = 255 - (255 - result) * (255 - img_float) / 255.0
                
        return np.clip(result, 0, 255).astype(np.uint8)

class EnhancedGradientProcessor:
    """Enhanced gradient processor with filtering pipeline"""
    
    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.filter_processor = ImageFilterProcessor(use_gpu)
        
    def compute_gradient(self, frame: np.ndarray, filters_config: Dict[str, Any] = None) -> np.ndarray:
        """Compute gradient with optional pre-filtering"""
        processed_frame = frame.copy()
        
        # Apply filters if configured
        if filters_config:
            processed_frame = self.apply_filters(processed_frame, filters_config)
        
        # Convert to grayscale for gradient computation
        if len(processed_frame.shape) == 3:
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
        
        if self.use_gpu and GPU_AVAILABLE:
            gradient = self._compute_gradient_gpu(processed_frame)
        else:
            gradient = self._compute_gradient_cpu(processed_frame)

        if filters_config and filters_config.get('gaussian_smoothing_3d', False):
            sigma = float(filters_config.get('gaussian_smoothing_3d_sigma', 1.0))
            if sigma > 0:
                smoothed = gaussian_filter(gradient.astype(np.float32), sigma=sigma)
                max_val = float(np.max(smoothed))
                if max_val > 0:
                    smoothed = smoothed / max_val * 255.0
                gradient = np.clip(smoothed, 0, 255).astype(np.uint8)

        return gradient
    
    def apply_filters(self, image: np.ndarray, filters_config: Dict[str, Any]) -> np.ndarray:
        """Apply comprehensive configured filters to image"""
        processed = image.copy()
        all_results = []
        
        # === PRE-PROCESSING FILTERS ===
        if filters_config.get('gaussian_blur', False):
            sigma = filters_config.get('gaussian_sigma', 1.0)
            processed = self.filter_processor.apply_gaussian_blur(processed, sigma)
        
        if filters_config.get('salt_pepper_noise', False):
            amount = filters_config.get('salt_pepper_amount', 0.05)
            processed = self.filter_processor.apply_salt_pepper_noise(processed, amount)
        
        if filters_config.get('bilateral_filter', False):
            d = filters_config.get('bilateral_d', 9)
            sigma_color = filters_config.get('bilateral_sigma_color', 75)
            sigma_space = filters_config.get('bilateral_sigma_space', 75)
            processed = self.filter_processor.apply_bilateral_filter(processed, d, sigma_color, sigma_space)
        
        # === CONTRAST ADJUSTMENT ===
        if filters_config.get('contrast_filter', False):
            alpha = filters_config.get('contrast_alpha', 1.5)
            processed = self.filter_processor.apply_contrast_filter(processed, alpha)
        
        if filters_config.get('exposure_filter', False):
            gamma = filters_config.get('exposure_gamma', 1.2)
            processed = self.filter_processor.apply_exposure_filter(processed, gamma)
        
        # === NOISE NORMALIZATION ===
        if filters_config.get('noise_normalize', False):
            target_noise = filters_config.get('target_noise_level', 0.3)
            noise_type = filters_config.get('noise_type', 'gaussian')
            processed = self.filter_processor.add_noise_to_match_level(processed, target_noise, noise_type)
        
        # === DERIVATIVE OPERATIONS ===
        if filters_config.get('derivative_x', False):
            result = self.filter_processor.apply_derivative_x(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        if filters_config.get('derivative_y', False):
            result = self.filter_processor.apply_derivative_y(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        if filters_config.get('derivative_xy', False):
            result = self.filter_processor.apply_derivative_xy(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        if filters_config.get('derivative_laplacian', False):
            result = self.filter_processor.apply_laplacian(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        if filters_config.get('sobel_x', False):
            result = self.filter_processor.apply_sobel_x(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        if filters_config.get('sobel_y', False):
            result = self.filter_processor.apply_sobel_y(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        if filters_config.get('sobel_combined', False):
            result = self.filter_processor.apply_sobel_combined(processed)
            if len(result.shape) == 2 and len(image.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            all_results.append(result)
        
        # === COLOR OPERATIONS ===
        if filters_config.get('heatmap', False):
            all_results.append(self.filter_processor.apply_heatmap(processed))
        
        if filters_config.get('jet_colormap', False):
            all_results.append(self.filter_processor.apply_jet_colormap(processed))
        
        if filters_config.get('black_white', False):
            threshold = filters_config.get('bw_threshold', 127)
            all_results.append(self.filter_processor.apply_black_white_threshold(processed, threshold))
        
        if filters_config.get('grayscale', False):
            all_results.append(self.filter_processor.apply_grayscale(processed))
        
        if filters_config.get('inverted', False):
            all_results.append(self.filter_processor.apply_inverted(processed))
        
        # === CHROMATIC FILTERING ===
        if filters_config.get('white_only', False):
            threshold = filters_config.get('white_threshold', 200)
            all_results.append(self.filter_processor.apply_white_only(processed, threshold))
        
        if filters_config.get('black_only', False):
            threshold = filters_config.get('black_threshold', 55)
            all_results.append(self.filter_processor.apply_black_only(processed, threshold))
        
        if filters_config.get('black_to_white', False):
            threshold = filters_config.get('black_to_white_threshold', 50)
            all_results.append(self.filter_processor.apply_black_to_white_replacement(processed, threshold))

        
        # === MORPHOLOGICAL OPERATIONS ===
        if filters_config.get('morph_erosion', False):
            kernel_size = filters_config.get('morph_kernel_size', 5)
            all_results.append(self.filter_processor.apply_morphological_erosion(processed, kernel_size))
        
        if filters_config.get('morph_dilation', False):
            kernel_size = filters_config.get('morph_kernel_size', 5)
            all_results.append(self.filter_processor.apply_morphological_dilation(processed, kernel_size))
        
        if filters_config.get('morph_opening', False):
            kernel_size = filters_config.get('morph_kernel_size', 5)
            all_results.append(self.filter_processor.apply_morphological_opening(processed, kernel_size))
        
        if filters_config.get('morph_closing', False):
            kernel_size = filters_config.get('morph_kernel_size', 5)
            all_results.append(self.filter_processor.apply_morphological_closing(processed, kernel_size))
        
        # === LEGACY FILTERS FOR BACKWARD COMPATIBILITY ===
        if filters_config.get('gaussian_noise', False):
            mean = filters_config.get('noise_mean', 0)
            std = filters_config.get('noise_std', 25)
            processed = self.filter_processor.apply_gaussian_noise(processed, mean, std)
        
        if filters_config.get('bw_composite', False):
            threshold = filters_config.get('bw_threshold', 128)
            processed = self.filter_processor.create_bw_composite(processed, threshold)
        
        # === COMPOSITE RESULTS ===
        if not all_results:
            return processed
        else:
            # Composite all results using specified operation
            operation = filters_config.get('composite_operation', 'add')
            return self.filter_processor.composite_images(all_results, operation)
    
    def _compute_gradient_gpu(self, frame: np.ndarray) -> np.ndarray:
        """GPU-accelerated gradient computation using CuPy"""
        try:
            gpu_frame = cp.asarray(frame, dtype=cp.float32)
            
            # Sobel operators
            grad_x = cp.abs(self._sobel_x_gpu(gpu_frame))
            grad_y = cp.abs(self._sobel_y_gpu(gpu_frame))
            
            # Gradient magnitude
            gradient = cp.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize
            if cp.max(gradient) > 0:
                gradient = gradient / cp.max(gradient) * 255.0
            
            return cp.asnumpy(gradient).astype(np.uint8)
            
        except Exception as e:
            print(f"GPU processing failed: {e}. Using CPU fallback.")
            return self._compute_gradient_cpu(frame)
    
    def _sobel_x_gpu(self, image: cp.ndarray) -> cp.ndarray:
        """Sobel X operator on GPU"""
        from cupyx.scipy import ndimage
        kernel = cp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=cp.float32)
        return ndimage.convolve(image, kernel, mode='reflect')
    
    def _sobel_y_gpu(self, image: cp.ndarray) -> cp.ndarray:
        """Sobel Y operator on GPU"""
        from cupyx.scipy import ndimage
        kernel = cp.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=cp.float32)
        return ndimage.convolve(image, kernel, mode='reflect')
    
    def _compute_gradient_cpu(self, frame: np.ndarray) -> np.ndarray:
        """CPU gradient computation using OpenCV"""
        grad_x = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient = np.sqrt(grad_x**2 + grad_y**2)
        
        if np.max(gradient) > 0:
            gradient = gradient / np.max(gradient) * 255
        
        return gradient.astype(np.uint8)

class Enhanced3DRenderer:
    """Enhanced 3D renderer with additional visualization options"""
    
    def __init__(self, width: int = 800, height: int = 600, dpi: int = 100):
        self.width = width
        self.height = height
        self.dpi = dpi
        self.color_mode = 'heatmap'
        self.fig_width = width / dpi
        self.fig_height = height / dpi

        self.cone_detection_enabled = False
        self.cone_peak_percentile = 99.0
        self.cone_max_peaks = 150
        self.cone_neighborhood = 5

        self.cone_min_radius_px = 0.0
        self.cone_max_radius_px = 1000000.0
        self.cone_radius_scale = 1.0
        self.cone_height = 0.08
    
    def get_colormap(self):
        """Get matplotlib colormap based on color mode"""
        if self.color_mode == 'spectrum':
            import matplotlib.colors as mcolors
            colors = [
                '#8B00FF', '#4B0082', '#0000FF', '#00FFFF',
                '#00FF00', '#FFFF00', '#FFA500', '#FF0000'
            ]
            n_bins = 256
            cmap = mcolors.LinearSegmentedColormap.from_list('spectrum', colors, N=n_bins)
            return cmap
        elif self.color_mode == 'topographic':
            import matplotlib.colors as mcolors
            colors = [
                '#000040', '#0000CC', '#0080FF', '#00FFFF', '#00FF00',
                '#80FF00', '#FFFF00', '#FF8000', '#FF0000', '#CC0000'
            ]
            n_bins = 256
            cmap = mcolors.LinearSegmentedColormap.from_list('topographic', colors, N=n_bins)
            return cmap
        else:
            colormaps = {
                'grayscale': 'gray',
                'heatmap': 'hot',
                'rainbow': 'rainbow'
            }
            return colormaps.get(self.color_mode, 'viridis')
    
    def render_gradient_surface(self, gradient: np.ndarray, rotation_angle: float = 0, 
                               camera_pos: tuple = (2, 2, 3), zoom_angle: float = 45) -> np.ndarray:
        """Render 3D gradient surface using matplotlib"""
        fig = plt.figure(figsize=(self.fig_width, self.fig_height), dpi=self.dpi, facecolor='black')
        ax = fig.add_subplot(111, projection='3d', facecolor='black')
        
        # Downsample for performance
        h, w = gradient.shape
        if h > 80 or w > 80:
            scale = min(80/h, 80/w)
            new_h, new_w = int(h * scale), int(w * scale)
            gradient = cv2.resize(gradient, (new_w, new_h))
            h, w = new_h, new_w
        
        # Create meshgrid
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        X, Y = np.meshgrid(x, y)
        
        # Height mapping from gradient
        Z = gradient.astype(np.float32) / 255.0 * 0.5

        cmap = self.get_colormap()
        if isinstance(cmap, str):
            cmap = plt.get_cmap(cmap)
        z_quad = (Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:] + Z[1:, 1:]) * 0.25
        norm = np.clip(z_quad / 0.5, 0.0, 1.0)
        facecolors = cmap(norm)

        cone_coords = None
        cone_radii = None
        if self.cone_detection_enabled:
            cone_coords, cone_radii = detect_cone_peaks(
                gradient,
                peak_percentile=self.cone_peak_percentile,
                max_peaks=self.cone_max_peaks,
                neighborhood=self.cone_neighborhood,
                min_radius_px=self.cone_min_radius_px,
                max_radius_px=self.cone_max_radius_px,
            )

        ax.plot_surface(
            X,
            Y,
            Z,
            facecolors=facecolors,
            alpha=0.9,
            linewidth=0,
            antialiased=True,
            shade=True,
        )

        if cone_coords is not None and cone_coords.size > 0:
            n_theta = 10
            theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
            theta = np.concatenate([theta, theta[:1]])
            rad = np.linspace(0.0, 1.0, 2)
            tt, rr = np.meshgrid(theta, rad, indexing='ij')

            x_unit = rr * np.cos(tt)
            y_unit = rr * np.sin(tt)
            z_unit = 1.0 - rr

            dx = 2.0 / max(w - 1, 1)
            dy = 2.0 / max(h - 1, 1)
            base_radius = max(dx, dy) * 2.0
            cone_height = float(self.cone_height)
            base_lift = 0.002

            cone_color = (0.65, 0.0, 0.85)

            radius_scale = float(self.cone_radius_scale)
            if radius_scale <= 0:
                radius_scale = 1.0

            for idx, yx in enumerate(cone_coords):
                iy = int(yx[0])
                ix = int(yx[1])

                if iy < 0 or iy >= h or ix < 0 or ix >= w:
                    continue

                xp = float(x[ix])
                yp = float(y[iy])
                zp = float(Z[iy, ix])

                est_radius_px = float(cone_radii[idx]) if cone_radii is not None else 0.0

                r_world = (max(dx, dy) * est_radius_px) * radius_scale
                if r_world <= 0:
                    r_world = base_radius

                Xc = xp + x_unit * r_world
                Yc = yp + y_unit * r_world
                Zc = zp + base_lift + z_unit * cone_height

                ax.plot_surface(
                    Xc,
                    Yc,
                    Zc,
                    color=cone_color,
                    linewidth=0,
                    antialiased=True,
                    shade=True,
                    alpha=0.95,
                )
        
        # Set viewing angle with rotation and camera position
        ax.view_init(elev=45, azim=rotation_angle)
        
        # Configure axes
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(0, 0.5)
        
        # Set camera position
        ax.dist = 10 - (camera_pos[2] - 0.5) * 2
        
        # Style the plot
        ax.set_facecolor('black')
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        
        # Make panes transparent
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('none')
        ax.yaxis.pane.set_edgecolor('none')
        ax.zaxis.pane.set_edgecolor('none')
        
        # Render to buffer
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        buf = buf[:, :, :3]  # Convert RGBA to RGB
        
        plt.close(fig)
        return buf

class EnhancedVideoProcessor:
    """Enhanced video processor with filtering capabilities"""
    
    def __init__(self, input_path: str, output_path: str, 
                 width: int = 800, height: int = 600,
                 fps: int = 30, use_gpu: bool = True,
                 color_mode: str = 'heatmap', 
                 filters_config: Dict[str, Any] = None):
        
        self.input_path = input_path
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.color_mode = color_mode
        self.filters_config = filters_config or {}
        
        # Setup processors
        self.gradient_processor = EnhancedGradientProcessor(use_gpu)
        self.renderer = Enhanced3DRenderer(width, height)
        self.renderer.color_mode = color_mode

        self.renderer.cone_detection_enabled = bool(self.filters_config.get('cone_detection', False))
        self.renderer.cone_peak_percentile = float(self.filters_config.get('cone_peak_percentile', 99.0))
        self.renderer.cone_max_peaks = int(self.filters_config.get('cone_max_peaks', 150))
        self.renderer.cone_neighborhood = int(self.filters_config.get('cone_neighborhood', 5))

        self.renderer.cone_min_radius_px = float(self.filters_config.get('cone_min_radius_px', 0.0))
        self.renderer.cone_max_radius_px = float(self.filters_config.get('cone_max_radius_px', 1000000.0))
        self.renderer.cone_radius_scale = float(self.filters_config.get('cone_radius_scale', 1.0))
        self.renderer.cone_height = float(self.filters_config.get('cone_height', 0.08))
        
        print(f"Enhanced processor initialized - GPU: {use_gpu and GPU_AVAILABLE}")
        print(f"Filters enabled: {list(self.filters_config.keys())}")
    
    def process_frame(self, frame: np.ndarray, frame_num: int, enable_rotation: bool = True, 
                     camera_pos: tuple = (2, 2, 3), zoom_angle: float = 45) -> np.ndarray:
        """Process a single frame with filtering"""
        gradient = self.gradient_processor.compute_gradient(frame, self.filters_config)
        rotation_angle = (frame_num * 2) % 360 if enable_rotation else 0
        return self.renderer.render_gradient_surface(gradient, rotation_angle, camera_pos, zoom_angle)
    
    def process_video(self):
        """Main video processing pipeline"""
        print(f"Processing: {self.input_path} -> {self.output_path}")
        
        # Open video
        cap = cv2.VideoCapture(self.input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.input_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Input: {total_frames} frames at {original_fps:.1f} FPS")
        print(f"Output: {total_frames} frames, {self.fps} FPS, {self.width}x{self.height}")
        
        # Setup writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.width, self.height))
        
        try:
            # Process frames
            start_time = time.time()
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame, frame_count)
                out.write(processed_frame)
                
                frame_count += 1
                
                # Progress update
                progress = (frame_count / total_frames) * 100
                elapsed = time.time() - start_time
                if elapsed > 0:
                    fps = frame_count / elapsed
                    eta = (total_frames - frame_count) / fps if fps > 0 else 0
                    print(f"\rProgress: {progress:.1f}% ({frame_count}/{total_frames}) "
                          f"FPS: {fps:.1f} ETA: {eta:.1f}s", end='', flush=True)
            
            print(f"\nProcessing completed in {time.time() - start_time:.1f}s")
            return True
            
        except Exception as e:
            print(f"\nError during processing: {e}")
            return False
        finally:
            cap.release()
            out.release()
