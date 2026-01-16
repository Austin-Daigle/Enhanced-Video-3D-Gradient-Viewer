#!/usr/bin/env python3
"""
Video 3D Gradient Processor - GUI Version
User-friendly interface for converting videos to 3D gradient visualizations

Features:
- File browser for input video selection
- Real-time preview of processing
- Configurable output settings
- Progress tracking with cancel option
- GPU acceleration toggle
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import os
import sys
import time
import threading
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')  # Use Tkinter backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d import Axes3D

# Import our enhanced video processor
from enhanced_video_processor import EnhancedVideoProcessor, EnhancedGradientProcessor, Enhanced3DRenderer, detect_cone_peaks, cluster_peak_coords_to_boxes

# GPU check
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

class VideoGradientGUI:
    """Main GUI application for video 3D gradient processing"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Video 3D Gradient Processor")
        self.root.geometry("700x800")
        self.root.resizable(True, True)
        
        # Variables
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar(value="output_3d_gradient.mp4")
        self.width_var = tk.IntVar(value=800)
        self.height_var = tk.IntVar(value=600)
        self.fps_var = tk.IntVar(value=30)
        self.color_mode_var = tk.StringVar(value="heatmap")
        self.use_gpu_var = tk.BooleanVar(value=GPU_AVAILABLE)
        self.enable_rotation_var = tk.BooleanVar(value=True)
        self.camera_x_var = tk.DoubleVar(value=2.0)
        self.camera_y_var = tk.DoubleVar(value=2.0)
        self.camera_z_var = tk.DoubleVar(value=3.0)
        self.camera_zoom_var = tk.DoubleVar(value=45.0)
        
        # Comprehensive Filter variables from image_video_filter_gui.py
        # Pre-processing filters
        self.gaussian_blur_var = tk.BooleanVar()
        self.gaussian_sigma_var = tk.DoubleVar(value=1.0)
        self.salt_pepper_var = tk.BooleanVar()
        self.salt_pepper_amount_var = tk.DoubleVar(value=0.05)
        self.bilateral_filter_var = tk.BooleanVar()
        self.bilateral_d_var = tk.IntVar(value=9)
        
        # Derivative operations
        self.derivative_x_var = tk.BooleanVar()
        self.derivative_y_var = tk.BooleanVar()
        self.derivative_xy_var = tk.BooleanVar()
        self.derivative_laplacian_var = tk.BooleanVar()
        self.sobel_x_var = tk.BooleanVar()
        self.sobel_y_var = tk.BooleanVar()
        self.sobel_combined_var = tk.BooleanVar()
        
        # Color operations
        self.heatmap_var = tk.BooleanVar()
        self.jet_colormap_var = tk.BooleanVar()
        self.black_white_var = tk.BooleanVar()
        self.grayscale_var = tk.BooleanVar()
        self.inverted_var = tk.BooleanVar()
        
        # Chromatic filtering
        self.white_only_var = tk.BooleanVar()
        self.black_only_var = tk.BooleanVar()
        self.black_to_white_var = tk.BooleanVar()
        self.black_threshold_var = tk.IntVar(value=50)
        self.white_threshold_var = tk.IntVar(value=200)
        
        # Contrast and exposure
        self.contrast_filter_var = tk.BooleanVar()
        self.contrast_alpha_var = tk.DoubleVar(value=1.5)
        self.exposure_filter_var = tk.BooleanVar()
        self.exposure_gamma_var = tk.DoubleVar(value=1.2)
        
        # Noise normalization
        self.noise_normalize_var = tk.BooleanVar()
        self.target_noise_level_var = tk.DoubleVar(value=0.3)
        self.noise_type_var = tk.StringVar(value="gaussian")
        
        # Morphological operations
        self.morph_erosion_var = tk.BooleanVar()
        self.morph_dilation_var = tk.BooleanVar()
        self.morph_opening_var = tk.BooleanVar()
        self.morph_closing_var = tk.BooleanVar()
        self.morph_kernel_size_var = tk.IntVar(value=5)
        
        # Composite operation
        self.composite_operation_var = tk.StringVar(value="add")
        
        # Legacy filters for backward compatibility
        self.gaussian_noise_var = tk.BooleanVar()
        self.bw_composite_var = tk.BooleanVar()

        self.gaussian_smoothing_3d_var = tk.BooleanVar()
        self.gaussian_smoothing_3d_sigma_var = tk.DoubleVar(value=1.0)

        self.cone_detection_var = tk.BooleanVar()
        self.cone_peak_percentile_var = tk.DoubleVar(value=99.0)
        self.cone_max_peaks_var = tk.IntVar(value=150)
        self.cone_neighborhood_var = tk.IntVar(value=5)

        self.cone_min_radius_var = tk.DoubleVar(value=0.0)
        self.cone_max_radius_var = tk.DoubleVar(value=1000000.0)
        self.cone_radius_scale_var = tk.DoubleVar(value=1.0)
        self.cone_height_var = tk.DoubleVar(value=0.08)

        self.cone_cluster_distance_var = tk.IntVar(value=10)
        self.cone_cluster_box_thickness_var = tk.IntVar(value=2)

        self.cluster_export_cancelled = False
        self.cluster_export_progress_var = tk.DoubleVar(value=0)
        
        # Processing state
        self.is_processing = False
        self.processing_thread = None
        self.current_processor = None
        
        self.setup_ui()
        
        # Auto-detect videos in Inputs directory
        self.auto_detect_videos()
    
    def setup_ui(self):
        """Setup the enhanced user interface with comprehensive filters"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill='both', expand=True)
        
        # Create notebook for tabbed interface
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill='both', expand=True)
        
        # Main tab
        main_tab = ttk.Frame(notebook)
        notebook.add(main_tab, text="Main Settings")
        
        # Filters tab
        filters_tab = ttk.Frame(notebook)
        notebook.add(filters_tab, text="Image Filters")
        
        # Advanced tab
        advanced_tab = ttk.Frame(notebook)
        notebook.add(advanced_tab, text="Advanced")
        
        self.setup_main_tab(main_tab)
        self.setup_filters_tab(filters_tab)
        self.setup_advanced_tab(advanced_tab)
    
    def setup_main_tab(self, parent):
        """Setup main settings tab"""
        # Configure grid weights
        parent.columnconfigure(1, weight=1)
        
        row = 0
        
        # Title
        title_label = ttk.Label(parent, text="Enhanced Video 3D Gradient Processor", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=row, column=0, columnspan=3, pady=(0, 20))
        row += 1
        
        # Input file selection
        ttk.Label(parent, text="Input Video:").grid(row=row, column=0, sticky=tk.W, pady=5)
        input_frame = ttk.Frame(parent)
        input_frame.grid(row=row, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        input_frame.columnconfigure(0, weight=1)
        
        self.input_entry = ttk.Entry(input_frame, textvariable=self.input_path, width=50)
        self.input_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        
        ttk.Button(input_frame, text="Browse", command=self.browse_input).grid(row=0, column=1)
        row += 1
        
        # Output file
        ttk.Label(parent, text="Output File:").grid(row=row, column=0, sticky=tk.W, pady=5)
        output_frame = ttk.Frame(parent)
        output_frame.grid(row=row, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        output_frame.columnconfigure(0, weight=1)
        
        self.output_entry = ttk.Entry(output_frame, textvariable=self.output_path, width=50)
        self.output_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        
        ttk.Button(output_frame, text="Browse", command=self.browse_output).grid(row=0, column=1)
        row += 1
        
        # Basic Settings frame
        settings_frame = ttk.LabelFrame(parent, text="Basic Settings", padding="10")
        settings_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
        settings_frame.columnconfigure(1, weight=1)
        row += 1
        
        settings_row = 0
        
        # Resolution settings
        ttk.Label(settings_frame, text="Width:").grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        width_spin = ttk.Spinbox(settings_frame, from_=320, to=1920, textvariable=self.width_var, width=10)
        width_spin.grid(row=settings_row, column=1, sticky=tk.W, pady=2, padx=5)
        
        ttk.Label(settings_frame, text="Height:").grid(row=settings_row, column=2, sticky=tk.W, pady=2, padx=(20, 0))
        height_spin = ttk.Spinbox(settings_frame, from_=240, to=1080, textvariable=self.height_var, width=10)
        height_spin.grid(row=settings_row, column=3, sticky=tk.W, pady=2, padx=5)
        settings_row += 1
        
        # FPS setting
        ttk.Label(settings_frame, text="FPS:").grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        fps_spin = ttk.Spinbox(settings_frame, from_=15, to=60, textvariable=self.fps_var, width=10)
        fps_spin.grid(row=settings_row, column=1, sticky=tk.W, pady=2, padx=5)
        settings_row += 1
        
        # Color mode
        ttk.Label(settings_frame, text="Color Mode:").grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        color_combo = ttk.Combobox(settings_frame, textvariable=self.color_mode_var, 
                                  values=["heatmap", "rainbow", "grayscale", "spectrum", "topographic"], state="readonly", width=15)
        color_combo.grid(row=settings_row, column=1, sticky=tk.W, pady=2, padx=5)
        settings_row += 1
        
        # GPU acceleration
        gpu_check = ttk.Checkbutton(settings_frame, text="Use GPU Acceleration", 
                                   variable=self.use_gpu_var)
        gpu_check.grid(row=settings_row, column=0, columnspan=2, sticky=tk.W, pady=5)
        if not GPU_AVAILABLE:
            gpu_check.configure(state="disabled")
            ttk.Label(settings_frame, text="(CuPy not available)", foreground="gray").grid(
                row=settings_row, column=2, sticky=tk.W, pady=5)
        settings_row += 1
        
        # Rotation control
        rotation_check = ttk.Checkbutton(settings_frame, text="Enable Rotation (Spinning)", 
                                       variable=self.enable_rotation_var,
                                       command=self.on_rotation_toggle)
        rotation_check.grid(row=settings_row, column=0, columnspan=2, sticky=tk.W, pady=5)
        settings_row += 1
        
        # Camera position controls
        self.camera_label = ttk.Label(settings_frame, text="Camera Position:", font=("Arial", 9, "bold"))
        self.camera_label.grid(row=settings_row, column=0, columnspan=4, sticky=tk.W, pady=(10, 5))
        settings_row += 1
        
        # Camera X position
        self.camera_x_label = ttk.Label(settings_frame, text="X:")
        self.camera_x_label.grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        self.camera_x_slider = tk.Scale(settings_frame, from_=-5.0, to=5.0, resolution=0.1,
                                      orient=tk.HORIZONTAL, variable=self.camera_x_var, length=120)
        self.camera_x_slider.grid(row=settings_row, column=1, sticky=(tk.W, tk.E), pady=2, padx=2)
        self.camera_x_entry = ttk.Entry(settings_frame, textvariable=self.camera_x_var, width=6)
        self.camera_x_entry.grid(row=settings_row, column=2, sticky=tk.W, pady=2, padx=2)
        settings_row += 1
        
        # Camera Y position
        self.camera_y_label = ttk.Label(settings_frame, text="Y:")
        self.camera_y_label.grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        self.camera_y_slider = tk.Scale(settings_frame, from_=-5.0, to=5.0, resolution=0.1,
                                      orient=tk.HORIZONTAL, variable=self.camera_y_var, length=120)
        self.camera_y_slider.grid(row=settings_row, column=1, sticky=(tk.W, tk.E), pady=2, padx=2)
        self.camera_y_entry = ttk.Entry(settings_frame, textvariable=self.camera_y_var, width=6)
        self.camera_y_entry.grid(row=settings_row, column=2, sticky=tk.W, pady=2, padx=2)
        settings_row += 1
        
        # Camera Z position
        self.camera_z_label = ttk.Label(settings_frame, text="Z:")
        self.camera_z_label.grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        self.camera_z_slider = tk.Scale(settings_frame, from_=0.5, to=10.0, resolution=0.1,
                                      orient=tk.HORIZONTAL, variable=self.camera_z_var, length=120)
        self.camera_z_slider.grid(row=settings_row, column=1, sticky=(tk.W, tk.E), pady=2, padx=2)
        self.camera_z_entry = ttk.Entry(settings_frame, textvariable=self.camera_z_var, width=6)
        self.camera_z_entry.grid(row=settings_row, column=2, sticky=tk.W, pady=2, padx=2)
        settings_row += 1
        
        # Camera zoom angle
        self.camera_zoom_label = ttk.Label(settings_frame, text="Zoom Angle:")
        self.camera_zoom_label.grid(row=settings_row, column=0, sticky=tk.W, pady=2)
        self.camera_zoom_slider = tk.Scale(settings_frame, from_=10.0, to=120.0, resolution=1.0,
                                         orient=tk.HORIZONTAL, variable=self.camera_zoom_var, length=120)
        self.camera_zoom_slider.grid(row=settings_row, column=1, sticky=(tk.W, tk.E), pady=2, padx=2)
        self.camera_zoom_entry = ttk.Entry(settings_frame, textvariable=self.camera_zoom_var, width=6)
        self.camera_zoom_entry.grid(row=settings_row, column=2, sticky=tk.W, pady=2, padx=2)
        
        # Store camera control widgets for enabling/disabling
        self.camera_controls = [
            self.camera_label, self.camera_x_label, self.camera_y_label, 
            self.camera_z_label, self.camera_zoom_label,
            self.camera_x_slider, self.camera_y_slider, self.camera_z_slider, self.camera_zoom_slider,
            self.camera_x_entry, self.camera_y_entry, self.camera_z_entry, self.camera_zoom_entry
        ]
        
        # Initialize camera control state
        self.on_rotation_toggle()
        
        # Control buttons
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=row, column=0, columnspan=3, pady=10)
        row += 1
        
        self.preview_btn = ttk.Button(button_frame, text="Preview Frame", 
                                     command=self.preview_frame, state="disabled")
        self.preview_btn.pack(side=tk.LEFT, padx=5)
        
        self.process_btn = ttk.Button(button_frame, text="Process Video", 
                                     command=self.start_processing, state="disabled")
        self.process_btn.pack(side=tk.LEFT, padx=5)
        
        self.cancel_btn = ttk.Button(button_frame, text="Cancel", 
                                    command=self.cancel_processing, state="disabled")
        self.cancel_btn.pack(side=tk.LEFT, padx=5)
        
        self.play_btn = ttk.Button(button_frame, text="Play Output Video", 
                                  command=self.play_output_video, state="disabled")
        self.play_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_filtered_btn = ttk.Button(button_frame, text="Save Filtered Video", 
                                           command=self.save_filtered_video, state="disabled")
        self.save_filtered_btn.pack(side=tk.LEFT, padx=5)
        
        self.play_filtered_btn = ttk.Button(button_frame, text="Play Filtered Video", 
                                           command=self.play_filtered_video, state="disabled")
        self.play_filtered_btn.pack(side=tk.LEFT, padx=5)
        
        # Progress frame
        progress_frame = ttk.LabelFrame(parent, text="Progress", padding="10")
        progress_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        progress_frame.columnconfigure(0, weight=1)
        row += 1
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, 
                                           maximum=100, length=400)
        self.progress_bar.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=2)
        
        self.status_label = ttk.Label(progress_frame, text="Ready to process")
        self.status_label.grid(row=1, column=0, sticky=tk.W, pady=2)
        
        # Preview window reference
        self.preview_window = None
    
    def setup_filters_tab(self, parent):
        """Setup comprehensive filters tab"""
        # Create scrollable frame
        canvas = tk.Canvas(parent)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Pre-processing filters
        preprocess_frame = ttk.LabelFrame(scrollable_frame, text="Pre-processing Filters")
        preprocess_frame.pack(fill=tk.X, pady=5, padx=5)
        preprocess_frame.columnconfigure(1, weight=1)
        
        # Gaussian blur
        ttk.Checkbutton(preprocess_frame, text="Gaussian Blur", variable=self.gaussian_blur_var).grid(
            row=0, column=0, sticky="w", padx=5, pady=2)
        ttk.Scale(preprocess_frame, from_=0.1, to=10.0, variable=self.gaussian_sigma_var,
                 orient=tk.HORIZONTAL).grid(row=0, column=1, sticky="ew", padx=5, pady=2)
        
        # Salt and pepper noise
        ttk.Checkbutton(preprocess_frame, text="Salt & Pepper", variable=self.salt_pepper_var).grid(
            row=1, column=0, sticky="w", padx=5, pady=2)
        ttk.Scale(preprocess_frame, from_=0.01, to=0.5, variable=self.salt_pepper_amount_var,
                 orient=tk.HORIZONTAL).grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        
        # Bilateral filter
        bilateral_frame = ttk.Frame(preprocess_frame)
        bilateral_frame.grid(row=2, column=0, columnspan=2, sticky="w", padx=5, pady=2)
        ttk.Checkbutton(bilateral_frame, text="Bilateral Filter", variable=self.bilateral_filter_var).pack(side=tk.LEFT)
        ttk.Spinbox(bilateral_frame, from_=3, to=15, textvariable=self.bilateral_d_var, width=5).pack(side=tk.LEFT, padx=5)
        
        # Derivative operations
        derivative_frame = ttk.LabelFrame(scrollable_frame, text="Derivatives")
        derivative_frame.pack(fill=tk.X, pady=5, padx=5)
        
        derivatives = [
            ("∂/∂x", self.derivative_x_var),
            ("∂/∂y", self.derivative_y_var),
            ("∂x/∂y", self.derivative_xy_var),
            ("Laplacian", self.derivative_laplacian_var),
            ("Sobel X", self.sobel_x_var),
            ("Sobel Y", self.sobel_y_var),
            ("Sobel Combined", self.sobel_combined_var)
        ]
        
        # Create grid layout for derivatives (3 columns)
        for i, (text, var) in enumerate(derivatives):
            row = i // 3
            col = i % 3
            ttk.Checkbutton(derivative_frame, text=text, variable=var).grid(
                row=row, column=col, sticky="w", padx=5, pady=2)
        
        # Color operations
        color_frame = ttk.LabelFrame(scrollable_frame, text="Color Operations")
        color_frame.pack(fill=tk.X, pady=5, padx=5)
        
        color_ops = [
            ("Heatmap", self.heatmap_var),
            ("Jet Colormap", self.jet_colormap_var),
            ("Black & White", self.black_white_var),
            ("Grayscale", self.grayscale_var),
            ("Inverted", self.inverted_var)
        ]
        
        # Create grid layout for color operations (3 columns)
        for i, (text, var) in enumerate(color_ops):
            row = i // 3
            col = i % 3
            ttk.Checkbutton(color_frame, text=text, variable=var).grid(
                row=row, column=col, sticky="w", padx=5, pady=2)
        
        # Chromatic filtering
        chromatic_frame = ttk.LabelFrame(scrollable_frame, text="Chromatic Filtering")
        chromatic_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # Grid layout for chromatic filters (2 columns)
        ttk.Checkbutton(chromatic_frame, text="White Only", variable=self.white_only_var).grid(
            row=0, column=0, sticky="w", padx=5, pady=2)
        ttk.Checkbutton(chromatic_frame, text="Black Only", variable=self.black_only_var).grid(
            row=0, column=1, sticky="w", padx=5, pady=2)
        
        # Black to white with threshold (spans both columns)
        bw_frame = ttk.Frame(chromatic_frame)
        bw_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=5, pady=2)
        bw_frame.columnconfigure(1, weight=1)
        ttk.Checkbutton(bw_frame, text="Black to White", variable=self.black_to_white_var).grid(row=0, column=0, sticky="w")
        ttk.Scale(bw_frame, from_=0, to=128, variable=self.black_threshold_var,
                 orient=tk.HORIZONTAL).grid(row=0, column=1, sticky="ew", padx=(5,0))
        
        # Contrast and exposure
        contrast_frame = ttk.LabelFrame(scrollable_frame, text="Contrast & Exposure")
        contrast_frame.pack(fill=tk.X, pady=5, padx=5)
        
        # Contrast
        contrast_control = ttk.Frame(contrast_frame)
        contrast_control.pack(fill=tk.X, padx=5, pady=2)
        ttk.Checkbutton(contrast_control, text="Contrast", variable=self.contrast_filter_var).pack(side=tk.LEFT)
        ttk.Scale(contrast_control, from_=0.1, to=3.0, variable=self.contrast_alpha_var,
                 orient=tk.HORIZONTAL).pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Exposure
        exposure_control = ttk.Frame(contrast_frame)
        exposure_control.pack(fill=tk.X, padx=5, pady=2)
        ttk.Checkbutton(exposure_control, text="Exposure", variable=self.exposure_filter_var).pack(side=tk.LEFT)
        ttk.Scale(exposure_control, from_=0.1, to=3.0, variable=self.exposure_gamma_var,
                 orient=tk.HORIZONTAL).pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Morphological operations
        morph_frame = ttk.LabelFrame(scrollable_frame, text="Morphological")
        morph_frame.pack(fill=tk.X, pady=5, padx=5)
        
        morph_ops = [
            ("Erosion", self.morph_erosion_var),
            ("Dilation", self.morph_dilation_var),
            ("Opening", self.morph_opening_var),
            ("Closing", self.morph_closing_var)
        ]
        
        # Create grid layout for morphological operations (2 columns)
        for i, (text, var) in enumerate(morph_ops):
            row = i // 2
            col = i % 2
            ttk.Checkbutton(morph_frame, text=text, variable=var).grid(
                row=row, column=col, sticky="w", padx=5, pady=2)
        
        # Kernel size (spans both columns)
        kernel_frame = ttk.Frame(morph_frame)
        kernel_frame.grid(row=2, column=0, columnspan=2, sticky="w", padx=5, pady=2)
        ttk.Label(kernel_frame, text="Kernel Size:").pack(side=tk.LEFT)
        ttk.Spinbox(kernel_frame, from_=3, to=15, textvariable=self.morph_kernel_size_var, width=5).pack(side=tk.LEFT, padx=5)
        
        # Composite operation
        composite_frame = ttk.LabelFrame(scrollable_frame, text="Composite")
        composite_frame.pack(fill=tk.X, pady=5, padx=5)
        
        operations = ["add", "subtract", "multiply", "divide", "max", "min", "screen"]
        ttk.Combobox(composite_frame, textvariable=self.composite_operation_var, values=operations,
                    state="readonly").pack(fill=tk.X, padx=5, pady=2)
    
    def setup_advanced_tab(self, parent):
        """Setup advanced settings tab"""
        # Noise normalization
        noise_frame = ttk.LabelFrame(parent, text="Noise Normalization")
        noise_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Checkbutton(noise_frame, text="Enable Noise Normalization", 
                       variable=self.noise_normalize_var).pack(anchor="w", padx=5, pady=2)
        
        # Noise level
        noise_level_frame = ttk.Frame(noise_frame)
        noise_level_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(noise_level_frame, text="Target Noise Level:").pack(side=tk.LEFT)
        ttk.Scale(noise_level_frame, from_=0.0, to=1.0, variable=self.target_noise_level_var,
                 orient=tk.HORIZONTAL).pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Noise type
        noise_type_frame = ttk.Frame(noise_frame)
        noise_type_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(noise_type_frame, text="Noise Type:").pack(side=tk.LEFT)
        noise_types = ["gaussian", "uniform", "salt_pepper", "poisson", "speckle", "impulse"]
        ttk.Combobox(noise_type_frame, textvariable=self.noise_type_var, values=noise_types, 
                    state="readonly").pack(side=tk.LEFT, padx=5)

        smoothing_frame = ttk.LabelFrame(parent, text="3D Gaussian Smoothing")
        smoothing_frame.pack(fill=tk.X, pady=5, padx=5)

        ttk.Checkbutton(
            smoothing_frame,
            text="Enable 3D Gaussian Smoothing",
            variable=self.gaussian_smoothing_3d_var,
            command=self.on_gaussian_smoothing_toggle,
        ).pack(anchor="w", padx=5, pady=2)

        smoothing_sigma_frame = ttk.Frame(smoothing_frame)
        smoothing_sigma_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(smoothing_sigma_frame, text="Sigma:").pack(side=tk.LEFT)
        self.gaussian_smoothing_sigma_scale = ttk.Scale(
            smoothing_sigma_frame,
            from_=0.1,
            to=10.0,
            variable=self.gaussian_smoothing_3d_sigma_var,
            orient=tk.HORIZONTAL,
        )
        self.gaussian_smoothing_sigma_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.on_gaussian_smoothing_toggle()

        cone_frame = ttk.LabelFrame(parent, text="Cone Detection")
        cone_frame.pack(fill=tk.X, pady=5, padx=5)

        ttk.Checkbutton(
            cone_frame,
            text="Enable Cone Peak Highlighting",
            variable=self.cone_detection_var,
            command=self.on_cone_detection_toggle,
        ).pack(anchor="w", padx=5, pady=2)

        cone_percentile_frame = ttk.Frame(cone_frame)
        cone_percentile_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_percentile_frame, text="Peak Percentile:").pack(side=tk.LEFT)
        self.cone_percentile_scale = ttk.Scale(
            cone_percentile_frame,
            from_=80.0,
            to=99.9,
            variable=self.cone_peak_percentile_var,
            orient=tk.HORIZONTAL,
        )
        self.cone_percentile_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        cone_peaks_frame = ttk.Frame(cone_frame)
        cone_peaks_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_peaks_frame, text="Max Peaks:").pack(side=tk.LEFT)
        self.cone_max_peaks_spin = ttk.Spinbox(
            cone_peaks_frame,
            from_=1,
            to=2000,
            textvariable=self.cone_max_peaks_var,
            width=7,
        )
        self.cone_max_peaks_spin.pack(side=tk.LEFT, padx=5)

        cone_neighborhood_frame = ttk.Frame(cone_frame)
        cone_neighborhood_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_neighborhood_frame, text="Neighborhood:").pack(side=tk.LEFT)
        self.cone_neighborhood_spin = ttk.Spinbox(
            cone_neighborhood_frame,
            from_=3,
            to=21,
            increment=2,
            textvariable=self.cone_neighborhood_var,
            width=7,
        )
        self.cone_neighborhood_spin.pack(side=tk.LEFT, padx=5)

        cone_min_radius_frame = ttk.Frame(cone_frame)
        cone_min_radius_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_min_radius_frame, text="Min Radius (px):").pack(side=tk.LEFT)
        self.cone_min_radius_spin = ttk.Spinbox(
            cone_min_radius_frame,
            from_=0,
            to=1000,
            textvariable=self.cone_min_radius_var,
            width=7,
        )
        self.cone_min_radius_spin.pack(side=tk.LEFT, padx=5)

        cone_max_radius_frame = ttk.Frame(cone_frame)
        cone_max_radius_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_max_radius_frame, text="Max Radius (px):").pack(side=tk.LEFT)
        self.cone_max_radius_spin = ttk.Spinbox(
            cone_max_radius_frame,
            from_=0,
            to=1000,
            textvariable=self.cone_max_radius_var,
            width=7,
        )
        self.cone_max_radius_spin.pack(side=tk.LEFT, padx=5)

        cone_radius_scale_frame = ttk.Frame(cone_frame)
        cone_radius_scale_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_radius_scale_frame, text="Cone Radius Scale:").pack(side=tk.LEFT)
        self.cone_radius_scale_scale = ttk.Scale(
            cone_radius_scale_frame,
            from_=0.1,
            to=5.0,
            variable=self.cone_radius_scale_var,
            orient=tk.HORIZONTAL,
        )
        self.cone_radius_scale_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        cone_height_frame = ttk.Frame(cone_frame)
        cone_height_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_height_frame, text="Cone Height:").pack(side=tk.LEFT)
        self.cone_height_scale = ttk.Scale(
            cone_height_frame,
            from_=0.01,
            to=0.3,
            variable=self.cone_height_var,
            orient=tk.HORIZONTAL,
        )
        self.cone_height_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        cone_cluster_distance_frame = ttk.Frame(cone_frame)
        cone_cluster_distance_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_cluster_distance_frame, text="Cluster Distance (px):").pack(side=tk.LEFT)
        self.cone_cluster_distance_spin = ttk.Spinbox(
            cone_cluster_distance_frame,
            from_=1,
            to=200,
            textvariable=self.cone_cluster_distance_var,
            width=7,
        )
        self.cone_cluster_distance_spin.pack(side=tk.LEFT, padx=5)

        cone_box_thickness_frame = ttk.Frame(cone_frame)
        cone_box_thickness_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(cone_box_thickness_frame, text="Box Thickness:").pack(side=tk.LEFT)
        self.cone_box_thickness_spin = ttk.Spinbox(
            cone_box_thickness_frame,
            from_=1,
            to=20,
            textvariable=self.cone_cluster_box_thickness_var,
            width=7,
        )
        self.cone_box_thickness_spin.pack(side=tk.LEFT, padx=5)

        export_controls_frame = ttk.Frame(cone_frame)
        export_controls_frame.pack(fill=tk.X, padx=5, pady=(8, 2))

        self.export_cluster_boxes_btn = ttk.Button(
            export_controls_frame,
            text="Export Cluster Boxes Overlay",
            command=self.export_cone_cluster_boxes_video,
        )
        self.export_cluster_boxes_btn.pack(side=tk.LEFT)

        self.stop_export_cluster_boxes_btn = ttk.Button(
            export_controls_frame,
            text="Stop Export",
            command=self.cancel_cluster_boxes_export,
            state="disabled",
        )
        self.stop_export_cluster_boxes_btn.pack(side=tk.LEFT, padx=6)

        self.cluster_export_progress_bar = ttk.Progressbar(
            cone_frame,
            variable=self.cluster_export_progress_var,
            maximum=100,
            length=250,
        )
        self.cluster_export_progress_bar.pack(anchor="w", padx=5, pady=(2, 2))

        self.on_cone_detection_toggle()
        
        # Legacy filters
        legacy_frame = ttk.LabelFrame(parent, text="Legacy Filters")
        legacy_frame.pack(fill=tk.X, pady=5, padx=5)
        
        ttk.Checkbutton(legacy_frame, text="Gaussian Noise (Legacy)", 
                       variable=self.gaussian_noise_var).pack(anchor="w", padx=5, pady=2)
        ttk.Checkbutton(legacy_frame, text="B/W Composite (Legacy)", 
                       variable=self.bw_composite_var).pack(anchor="w", padx=5, pady=2)
    
    def auto_detect_videos(self):
        """Auto-detect videos in the Inputs directory"""
        inputs_dir = os.path.join(os.getcwd(), "Inputs (videos)")
        if os.path.exists(inputs_dir):
            video_files = [f for f in os.listdir(inputs_dir) 
                          if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
            if video_files:
                first_video = os.path.join(inputs_dir, video_files[0])
                self.input_path.set(first_video)
                self.update_ui_state()
    
    def browse_input(self):
        """Browse for input video file"""
        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
            ("MP4 files", "*.mp4"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Input Video",
            filetypes=filetypes,
            initialdir=os.path.join(os.getcwd(), "Inputs (videos)")
        )
        
        if filename:
            self.input_path.set(filename)
            self.update_ui_state()
    
    def browse_output(self):
        """Browse for output file location"""
        filename = filedialog.asksaveasfilename(
            title="Save Output Video As",
            defaultextension=".mp4",
            filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")]
        )
        
        if filename:
            self.output_path.set(filename)
            self.update_ui_state()
    
    def on_rotation_toggle(self):
        """Handle rotation checkbox toggle - disable camera controls when rotation is enabled"""
        rotation_enabled = self.enable_rotation_var.get()
        
        # When rotation is enabled, disable camera controls (spinning overrides manual positioning)
        # When rotation is disabled, enable camera controls for manual positioning
        state = "disabled" if rotation_enabled else "normal"
        
        for control in self.camera_controls:
            if hasattr(control, 'configure'):
                control.configure(state=state)
        
        # Update the camera label text to indicate why controls are disabled
        if rotation_enabled:
            self.camera_label.configure(text="Camera Position: (Disabled - Rotation Enabled)", 
                                      foreground="gray")
        else:
            self.camera_label.configure(text="Camera Position:", foreground="black")

    def on_gaussian_smoothing_toggle(self):
        state = "normal" if self.gaussian_smoothing_3d_var.get() else "disabled"
        if hasattr(self, 'gaussian_smoothing_sigma_scale'):
            self.gaussian_smoothing_sigma_scale.configure(state=state)

    def on_cone_detection_toggle(self):
        state = "normal" if self.cone_detection_var.get() else "disabled"
        if hasattr(self, 'cone_percentile_scale'):
            self.cone_percentile_scale.configure(state=state)
        if hasattr(self, 'cone_max_peaks_spin'):
            self.cone_max_peaks_spin.configure(state=state)
        if hasattr(self, 'cone_neighborhood_spin'):
            self.cone_neighborhood_spin.configure(state=state)
        if hasattr(self, 'cone_min_radius_spin'):
            self.cone_min_radius_spin.configure(state=state)
        if hasattr(self, 'cone_max_radius_spin'):
            self.cone_max_radius_spin.configure(state=state)
        if hasattr(self, 'cone_radius_scale_scale'):
            self.cone_radius_scale_scale.configure(state=state)
        if hasattr(self, 'cone_height_scale'):
            self.cone_height_scale.configure(state=state)
        if hasattr(self, 'cone_cluster_distance_spin'):
            self.cone_cluster_distance_spin.configure(state=state)
        if hasattr(self, 'cone_box_thickness_spin'):
            self.cone_box_thickness_spin.configure(state=state)
    
    def update_ui_state(self):
        """Update UI state based on current selections"""
        has_input = bool(self.input_path.get() and os.path.exists(self.input_path.get()))
        has_output = bool(self.output_path.get() and os.path.exists(self.output_path.get()))
        
        # Enable/disable buttons
        state = "normal" if has_input else "disabled"
        self.preview_btn.configure(state=state)
        self.process_btn.configure(state=state if not self.is_processing else "disabled")
        self.play_btn.configure(state="normal" if has_output else "disabled")
        
        # Enable filtered video buttons when input is available
        self.save_filtered_btn.configure(state=state)
        # Play filtered button will be enabled after saving filtered video

        if hasattr(self, 'export_cluster_boxes_btn'):
            self.export_cluster_boxes_btn.configure(state=state)
    
    def preview_frame(self):
        """Preview a frame from the selected video in separate window"""
        if not self.input_path.get():
            return
        
        try:
            # Read first frame
            cap = cv2.VideoCapture(self.input_path.get())
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                messagebox.showerror("Error", "Cannot read video frame")
                return
            
            # Get filters configuration
            filters_config = self.get_filters_config()
            
            # Process frame for preview
            gradient_processor = EnhancedGradientProcessor(self.use_gpu_var.get())
            gradient = gradient_processor.compute_gradient(frame, filters_config)
            
            # Create preview renderer
            renderer = Enhanced3DRenderer(600, 450, dpi=100)
            renderer.color_mode = self.color_mode_var.get()

            renderer.cone_detection_enabled = filters_config.get('cone_detection', False)
            renderer.cone_peak_percentile = filters_config.get('cone_peak_percentile', 99.0)
            renderer.cone_max_peaks = filters_config.get('cone_max_peaks', 150)
            renderer.cone_neighborhood = filters_config.get('cone_neighborhood', 5)
            renderer.cone_min_radius_px = filters_config.get('cone_min_radius_px', 0.0)
            renderer.cone_max_radius_px = filters_config.get('cone_max_radius_px', 1000000.0)
            renderer.cone_radius_scale = filters_config.get('cone_radius_scale', 1.0)
            renderer.cone_height = filters_config.get('cone_height', 0.08)
            
            # Get camera settings
            camera_pos = (self.camera_x_var.get(), self.camera_y_var.get(), self.camera_z_var.get())
            zoom_angle = self.camera_zoom_var.get()
            rotation_angle = 45 if self.enable_rotation_var.get() else 0
            
            # Render preview with camera settings
            preview_image = renderer.render_gradient_surface(gradient, rotation_angle, 
                                                           camera_pos=camera_pos, 
                                                           zoom_angle=zoom_angle)
            
            # Display in separate window
            self.show_preview_window(preview_image)
            
        except Exception as e:
            messagebox.showerror("Preview Error", f"Failed to generate preview:\n{e}")
    
    def show_preview_window(self, image: np.ndarray):
        """Display preview image in separate window"""
        # Close existing preview window if open
        if self.preview_window and self.preview_window.winfo_exists():
            self.preview_window.destroy()
        
        # Create new preview window
        self.preview_window = tk.Toplevel(self.root)
        self.preview_window.title("3D Gradient Preview")
        self.preview_window.geometry("650x500")
        self.preview_window.resizable(True, True)
        
        # Create frame for the preview
        preview_frame = ttk.Frame(self.preview_window, padding="10")
        preview_frame.pack(fill='both', expand=True)
        
        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(8, 6), dpi=80)
        ax.imshow(image)
        ax.axis('off')
        
        # Title with current settings
        rotation_status = "Rotating" if self.enable_rotation_var.get() else "Static"
        camera_info = f"Cam: ({self.camera_x_var.get():.1f}, {self.camera_y_var.get():.1f}, {self.camera_z_var.get():.1f})"
        zoom_info = f"Zoom: {self.camera_zoom_var.get():.0f}°"
        title = f"3D Gradient Preview - {self.color_mode_var.get().title()} - {rotation_status}\n{camera_info} - {zoom_info}"
        ax.set_title(title, fontsize=10, pad=20)
        
        # Embed in Tkinter window
        canvas = FigureCanvasTkAgg(fig, preview_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Add control buttons
        button_frame = ttk.Frame(self.preview_window)
        button_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Button(button_frame, text="Refresh Preview", 
                  command=self.preview_frame).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Close Preview", 
                  command=self.preview_window.destroy).pack(side=tk.RIGHT, padx=5)
        
        # Don't close the figure immediately - let the window handle it
        self.preview_window.protocol("WM_DELETE_WINDOW", lambda: [plt.close(fig), self.preview_window.destroy()])
    
    def start_processing(self):
        """Start video processing in background thread"""
        if self.is_processing:
            return
        
        # Validate inputs
        if not self.input_path.get() or not os.path.exists(self.input_path.get()):
            messagebox.showerror("Error", "Please select a valid input video")
            return
        
        if not self.output_path.get():
            messagebox.showerror("Error", "Please specify an output file")
            return
        
        # Create output directory if needed
        output_dir = os.path.dirname(self.output_path.get())
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Start processing thread
        self.is_processing = True
        self.processing_thread = threading.Thread(target=self.process_video_thread)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
        # Update UI
        self.process_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.status_label.configure(text="Starting processing...")
        self.progress_var.set(0)
    
    def process_video_thread(self):
        """Video processing thread"""
        try:
            # Create processor
            self.current_processor = VideoGradientProcessorGUI(
                input_path=self.input_path.get(),
                output_path=self.output_path.get(),
                width=self.width_var.get(),
                height=self.height_var.get(),
                fps=self.fps_var.get(),
                color_mode=self.color_mode_var.get(),
                use_gpu=self.use_gpu_var.get(),
                progress_callback=self.update_progress,
                enable_rotation=self.enable_rotation_var.get(),
                camera_pos=(self.camera_x_var.get(), self.camera_y_var.get(), self.camera_z_var.get()),
                zoom_angle=self.camera_zoom_var.get(),
                filters_config=self.get_filters_config()
            )
            
            success = self.current_processor.process_video()
            
            # Update UI on completion
            self.root.after(0, self.processing_complete, success)
            
        except Exception as e:
            self.root.after(0, self.processing_error, str(e))
    
    def update_progress(self, frame_num: int, total_frames: int, fps: float, eta: float):
        """Update progress from processing thread"""
        progress = (frame_num / total_frames) * 100
        status = f"Frame {frame_num}/{total_frames} ({progress:.1f}%) - {fps:.1f} FPS - ETA: {eta:.1f}s"
        
        # Update UI from main thread
        self.root.after(0, lambda: [
            self.progress_var.set(progress),
            self.status_label.configure(text=status)
        ])
    
    def processing_complete(self, success: bool):
        """Handle processing completion"""
        self.is_processing = False
        self.current_processor = None
        
        # Update UI
        self.process_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        
        if success:
            self.progress_var.set(100)
            self.status_label.configure(text="Processing completed successfully!")
            
            # Enable play button
            self.play_btn.configure(state="normal")
            
            # Show completion message
            size_mb = os.path.getsize(self.output_path.get()) / (1024 * 1024)
            messagebox.showinfo("Success", 
                              f"Video processing completed!\n\n"
                              f"Output: {self.output_path.get()}\n"
                              f"Size: {size_mb:.1f} MB\n\n"
                              f"Click 'Play Output Video' to view the result!")
        else:
            self.status_label.configure(text="Processing failed")
            messagebox.showerror("Error", "Video processing failed. Check console for details.")
    
    def processing_error(self, error_msg: str):
        """Handle processing error"""
        self.is_processing = False
        self.current_processor = None
        
        # Update UI
        self.process_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.status_label.configure(text="Processing failed")
        
        messagebox.showerror("Processing Error", f"An error occurred:\n{error_msg}")
    
    def get_filters_config(self):
        """Get comprehensive filter configuration"""
        return {
            # Pre-processing filters
            'gaussian_blur': self.gaussian_blur_var.get(),
            'gaussian_sigma': self.gaussian_sigma_var.get(),
            'salt_pepper_noise': self.salt_pepper_var.get(),
            'salt_pepper_amount': self.salt_pepper_amount_var.get(),
            'bilateral_filter': self.bilateral_filter_var.get(),
            'bilateral_d': self.bilateral_d_var.get(),
            
            # Derivative operations
            'derivative_x': self.derivative_x_var.get(),
            'derivative_y': self.derivative_y_var.get(),
            'derivative_xy': self.derivative_xy_var.get(),
            'derivative_laplacian': self.derivative_laplacian_var.get(),
            'sobel_x': self.sobel_x_var.get(),
            'sobel_y': self.sobel_y_var.get(),
            'sobel_combined': self.sobel_combined_var.get(),
            
            # Color operations
            'heatmap': self.heatmap_var.get(),
            'jet_colormap': self.jet_colormap_var.get(),
            'black_white': self.black_white_var.get(),
            'grayscale': self.grayscale_var.get(),
            'inverted': self.inverted_var.get(),
            
            # Chromatic filtering
            'white_only': self.white_only_var.get(),
            'white_threshold': self.white_threshold_var.get(),
            'black_only': self.black_only_var.get(),
            'black_threshold': self.black_threshold_var.get(),
            'black_to_white': self.black_to_white_var.get(),
            'black_to_white_threshold': self.black_threshold_var.get(),
            
            # Contrast and exposure
            'contrast_filter': self.contrast_filter_var.get(),
            'contrast_alpha': self.contrast_alpha_var.get(),
            'exposure_filter': self.exposure_filter_var.get(),
            'exposure_gamma': self.exposure_gamma_var.get(),
            
            # Noise normalization
            'noise_normalize': self.noise_normalize_var.get(),
            'target_noise_level': self.target_noise_level_var.get(),
            'noise_type': self.noise_type_var.get(),
            
            # Morphological operations
            'morph_erosion': self.morph_erosion_var.get(),
            'morph_dilation': self.morph_dilation_var.get(),
            'morph_opening': self.morph_opening_var.get(),
            'morph_closing': self.morph_closing_var.get(),
            'morph_kernel_size': self.morph_kernel_size_var.get(),
            
            # Composite operation
            'composite_operation': self.composite_operation_var.get(),
            
            # Legacy filters for backward compatibility
            'gaussian_noise': self.gaussian_noise_var.get(),
            'bw_composite': self.bw_composite_var.get(),

            'gaussian_smoothing_3d': self.gaussian_smoothing_3d_var.get(),
            'gaussian_smoothing_3d_sigma': self.gaussian_smoothing_3d_sigma_var.get(),

            'cone_detection': self.cone_detection_var.get(),
            'cone_peak_percentile': self.cone_peak_percentile_var.get(),
            'cone_max_peaks': self.cone_max_peaks_var.get(),
            'cone_neighborhood': self.cone_neighborhood_var.get(),
            'cone_min_radius_px': self.cone_min_radius_var.get(),
            'cone_max_radius_px': self.cone_max_radius_var.get(),
            'cone_radius_scale': self.cone_radius_scale_var.get(),
            'cone_height': self.cone_height_var.get(),
        }
    
    def play_output_video(self):
        """Open and play the output video"""
        output_path = self.output_path.get()
        
        if not output_path or not os.path.exists(output_path):
            messagebox.showerror("Error", "Output video file not found. Please process a video first.")
            return
        
        try:
            # Try to open with default system video player
            if sys.platform.startswith('win'):
                # Windows
                os.startfile(output_path)
            elif sys.platform.startswith('darwin'):
                # macOS
                os.system(f'open "{output_path}"')
            else:
                # Linux
                os.system(f'xdg-open "{output_path}"')
                
            self.status_label.configure(text=f"Opening video: {os.path.basename(output_path)}")
            
        except Exception as e:
            # Fallback: show video player window
            self.show_video_player(output_path)
    
    def show_video_player(self, video_path):
        """Show built-in video player window"""
        try:
            # Create video player window
            player_window = tk.Toplevel(self.root)
            player_window.title(f"Video Player - {os.path.basename(video_path)}")
            player_window.geometry("800x600")
            
            # Create frame for video display
            video_frame = ttk.Frame(player_window, padding="10")
            video_frame.pack(fill='both', expand=True)
            
            # Video info
            info_label = ttk.Label(video_frame, text=f"Playing: {os.path.basename(video_path)}")
            info_label.pack(pady=5)
            
            # Control buttons
            control_frame = ttk.Frame(video_frame)
            control_frame.pack(pady=10)
            
            ttk.Button(control_frame, text="Open in System Player", 
                      command=lambda: self.open_with_system_player(video_path)).pack(side=tk.LEFT, padx=5)
            ttk.Button(control_frame, text="Open File Location", 
                      command=lambda: self.open_file_location(video_path)).pack(side=tk.LEFT, padx=5)
            ttk.Button(control_frame, text="Close", 
                      command=player_window.destroy).pack(side=tk.LEFT, padx=5)
            
            # Video properties
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                duration = frame_count / fps if fps > 0 else 0
                
                props_text = f"Resolution: {width}x{height} | FPS: {fps:.1f} | Duration: {duration:.1f}s | Frames: {frame_count}"
                props_label = ttk.Label(video_frame, text=props_text)
                props_label.pack(pady=5)
                
                cap.release()
            
            # Instructions
            instructions = ttk.Label(video_frame, 
                                   text="Click 'Open in System Player' to play the video with your default video player.\n"
                                        "Or click 'Open File Location' to view the file in your file manager.",
                                   justify=tk.CENTER)
            instructions.pack(pady=20)
            
        except Exception as e:
            messagebox.showerror("Error", f"Cannot open video player: {e}")
    
    def open_with_system_player(self, video_path):
        """Open video with system default player"""
        try:
            if sys.platform.startswith('win'):
                os.startfile(video_path)
            elif sys.platform.startswith('darwin'):
                os.system(f'open "{video_path}"')
            else:
                os.system(f'xdg-open "{video_path}"')
        except Exception as e:
            messagebox.showerror("Error", f"Cannot open video: {e}")
    
    def open_file_location(self, video_path):
        """Open file location in file manager"""
        try:
            if sys.platform.startswith('win'):
                os.system(f'explorer /select,"{video_path}"')
            elif sys.platform.startswith('darwin'):
                os.system(f'open -R "{video_path}"')
            else:
                os.system(f'xdg-open "{os.path.dirname(video_path)}"')
        except Exception as e:
            messagebox.showerror("Error", f"Cannot open file location: {e}")
    
    def save_filtered_video(self):
        """Save video with filters applied (before 3D gradient processing)"""
        if not self.input_path.get() or not os.path.exists(self.input_path.get()):
            messagebox.showerror("Error", "Please select a valid input video")
            return
        
        # Ask for output location
        output_path = filedialog.asksaveasfilename(
            title="Save Filtered Video",
            defaultextension=".mp4",
            filetypes=[
                ("MP4 files", "*.mp4"),
                ("AVI files", "*.avi"),
                ("MOV files", "*.mov"),
                ("All files", "*.*")
            ],
            initialdir=os.path.dirname(self.output_path.get()) if self.output_path.get() else None,
            initialfile=f"filtered_{os.path.splitext(os.path.basename(self.input_path.get()))[0]}.mp4"
        )
        
        if not output_path:
            return
        
        # Create output directory if needed
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Start processing in background thread
        self.filtered_output_path = output_path
        self.is_processing = True
        
        # Update UI
        self.save_filtered_btn.configure(state="disabled")
        self.status_label.configure(text="Saving filtered video...")
        self.progress_var.set(0)
        
        # Start processing thread
        processing_thread = threading.Thread(target=self.save_filtered_video_thread)
        processing_thread.daemon = True
        processing_thread.start()
    
    def save_filtered_video_thread(self):
        """Process and save filtered video in background thread"""
        try:
            # Open input video
            cap = cv2.VideoCapture(self.input_path.get())
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {self.input_path.get()}")
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Setup writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(self.filtered_output_path, fourcc, fps, (width, height))
            
            # Get filter configuration
            filters_config = self.get_filters_config()
            
            # Create gradient processor for filtering
            from enhanced_video_processor import EnhancedGradientProcessor
            gradient_processor = EnhancedGradientProcessor(use_gpu=self.use_gpu_var.get())
            
            frame_count = 0
            
            while True:
                if self.cluster_export_cancelled:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Apply filters only (no gradient computation)
                filtered_frame = gradient_processor.apply_filters(frame, filters_config)
                
                # Write filtered frame
                out.write(filtered_frame)
                
                frame_count += 1
                
                # Update progress
                progress = (frame_count / total_frames) * 100
                self.root.after(0, lambda p=progress: self.progress_var.set(p))
                self.root.after(0, lambda f=frame_count, t=total_frames: 
                               self.status_label.configure(text=f"Saving filtered video... {f}/{t} frames"))
            
            # Clean up
            cap.release()
            out.release()
            
            # Update UI on completion
            self.root.after(0, self.filtered_video_save_complete, True)
            
        except Exception as e:
            self.root.after(0, self.filtered_video_save_complete, False, str(e))
    
    def filtered_video_save_complete(self, success, error_msg=None):
        """Handle completion of filtered video save"""
        self.is_processing = False
        
        # Update UI
        self.save_filtered_btn.configure(state="normal")
        
        if success:
            self.progress_var.set(100)
            self.status_label.configure(text="Filtered video saved successfully!")
            
            # Enable play filtered video button
            self.play_filtered_btn.configure(state="normal")
            
            # Show completion message
            size_mb = os.path.getsize(self.filtered_output_path) / (1024 * 1024)
            messagebox.showinfo("Success", 
                              f"Filtered video saved successfully!\n"
                              f"Location: {self.filtered_output_path}\n"
                              f"Size: {size_mb:.1f} MB")
        else:
            self.status_label.configure(text="Failed to save filtered video")
            messagebox.showerror("Error", f"Failed to save filtered video:\n{error_msg}")
    
    def play_filtered_video(self):
        """Play the saved filtered video"""
        if hasattr(self, 'filtered_output_path') and os.path.exists(self.filtered_output_path):
            self.show_video_player(self.filtered_output_path)
        else:
            messagebox.showerror("Error", "No filtered video found. Please save a filtered video first.")

    def export_cone_cluster_boxes_video(self):
        if self.is_processing:
            return
        if not self.input_path.get() or not os.path.exists(self.input_path.get()):
            messagebox.showerror("Error", "Please select a valid input video")
            return
        if not self.cone_detection_var.get():
            messagebox.showerror("Error", "Enable Cone Peak Highlighting to export cluster boxes overlay")
            return

        output_path = filedialog.asksaveasfilename(
            title="Save Cluster Boxes Overlay Video",
            defaultextension=".mp4",
            filetypes=[
                ("MP4 files", "*.mp4"),
                ("AVI files", "*.avi"),
                ("MOV files", "*.mov"),
                ("All files", "*.*"),
            ],
            initialdir=os.path.dirname(self.output_path.get()) if self.output_path.get() else None,
            initialfile=f"cluster_boxes_{os.path.splitext(os.path.basename(self.input_path.get()))[0]}.mp4",
        )
        if not output_path:
            return

        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        self.cluster_boxes_output_path = output_path
        self.is_processing = True
        self.cluster_export_cancelled = False

        self.status_label.configure(text="Exporting cluster boxes overlay...")
        self.progress_var.set(0)
        self.cluster_export_progress_var.set(0)

        self.process_btn.configure(state="disabled")
        self.preview_btn.configure(state="disabled")
        self.save_filtered_btn.configure(state="disabled")
        if hasattr(self, 'export_cluster_boxes_btn'):
            self.export_cluster_boxes_btn.configure(state="disabled")
        if hasattr(self, 'stop_export_cluster_boxes_btn'):
            self.stop_export_cluster_boxes_btn.configure(state="normal")

        processing_thread = threading.Thread(target=self.export_cone_cluster_boxes_video_thread)
        processing_thread.daemon = True
        processing_thread.start()

    def cancel_cluster_boxes_export(self):
        if not self.is_processing:
            return
        self.cluster_export_cancelled = True
        self.status_label.configure(text="Stopping cluster boxes export...")

    def export_cone_cluster_boxes_video_thread(self):
        try:
            cap = cv2.VideoCapture(self.input_path.get())
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {self.input_path.get()}")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(self.cluster_boxes_output_path, fourcc, fps, (width, height))
            if not out.isOpened():
                raise ValueError(f"Cannot create output: {self.cluster_boxes_output_path}")

            filters_config = self.get_filters_config()
            gradient_processor = EnhancedGradientProcessor(use_gpu=self.use_gpu_var.get())

            frame_count = 0
            cluster_distance = int(self.cone_cluster_distance_var.get())
            thickness = int(self.cone_cluster_box_thickness_var.get())

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                gradient = gradient_processor.compute_gradient(frame, filters_config)
                coords, _radii = detect_cone_peaks(
                    gradient,
                    peak_percentile=filters_config.get('cone_peak_percentile', 99.0),
                    max_peaks=filters_config.get('cone_max_peaks', 150),
                    neighborhood=filters_config.get('cone_neighborhood', 5),
                    min_radius_px=filters_config.get('cone_min_radius_px', 0.0),
                    max_radius_px=filters_config.get('cone_max_radius_px', 1000000.0),
                )
                boxes = cluster_peak_coords_to_boxes(coords, gradient.shape, cluster_distance_px=cluster_distance)

                for (x0, y0, x1, y1) in boxes:
                    cv2.rectangle(frame, (int(x0), int(y0)), (int(x1), int(y1)), (255, 0, 255), thickness)

                out.write(frame)

                frame_count += 1
                if total_frames > 0:
                    progress = (frame_count / total_frames) * 100
                    self.root.after(0, lambda p=progress: self.progress_var.set(p))
                    self.root.after(0, lambda p=progress: self.cluster_export_progress_var.set(p))
                    self.root.after(0, lambda f=frame_count, t=total_frames: self.status_label.configure(
                        text=f"Exporting cluster boxes overlay... {f}/{t} frames"))

            cap.release()
            out.release()

            if self.cluster_export_cancelled:
                try:
                    os.remove(self.cluster_boxes_output_path)
                except Exception:
                    pass
                self.root.after(0, self.export_cluster_boxes_complete, False, None, True)
            else:
                self.root.after(0, self.export_cluster_boxes_complete, True)

        except Exception as e:
            self.root.after(0, self.export_cluster_boxes_complete, False, str(e), False)

    def export_cluster_boxes_complete(self, success, error_msg=None, cancelled=False):
        self.is_processing = False
        self.cluster_export_cancelled = False
        if hasattr(self, 'stop_export_cluster_boxes_btn'):
            self.stop_export_cluster_boxes_btn.configure(state="disabled")
        self.update_ui_state()

        if cancelled:
            self.cluster_export_progress_var.set(0)
            self.status_label.configure(text="Cluster boxes overlay export cancelled")
            return

        if success:
            self.progress_var.set(100)
            self.cluster_export_progress_var.set(100)
            self.status_label.configure(text="Cluster boxes overlay export completed")
            size_mb = os.path.getsize(self.cluster_boxes_output_path) / (1024 * 1024)
            messagebox.showinfo(
                "Success",
                f"Cluster boxes overlay saved successfully!\n"
                f"Location: {self.cluster_boxes_output_path}\n"
                f"Size: {size_mb:.1f} MB",
            )
        else:
            self.cluster_export_progress_var.set(0)
            self.status_label.configure(text="Cluster boxes overlay export failed")
            messagebox.showerror("Error", f"Failed to export cluster boxes overlay:\n{error_msg}")

    def cancel_processing(self):
        """Cancel current processing"""
        if self.is_processing and self.current_processor:
            self.current_processor.cancel()
            self.status_label.configure(text="Cancelling...")

class VideoGradientProcessorGUI(EnhancedVideoProcessor):
    """Extended processor with GUI progress callbacks"""
    
    def __init__(self, *args, progress_callback=None, enable_rotation=True, 
                 camera_pos=(2, 2, 3), zoom_angle=45, filters_config=None, **kwargs):
        super().__init__(*args, filters_config=filters_config, **kwargs)
        self.progress_callback = progress_callback
        self.cancelled = False
        self.enable_rotation = enable_rotation
        self.camera_pos = camera_pos
        self.zoom_angle = zoom_angle
    
    def cancel(self):
        """Cancel processing"""
        self.cancelled = True
    
    def process_video(self):
        """Override with progress callbacks"""
        print(f"Processing: {self.input_path} -> {self.output_path}")
        
        # Open video
        cap = cv2.VideoCapture(self.input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.input_path}")
        
        # Get properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Input: {total_frames} frames at {original_fps:.1f} FPS")
        
        # Setup writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, 
                               (self.width, self.height))
        
        if not writer.isOpened():
            raise ValueError(f"Cannot create output: {self.output_path}")
        
        try:
            start_time = time.time()
            frame_count = 0
            
            while not self.cancelled:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame with camera settings
                processed_frame = self.process_frame(frame, frame_count, self.enable_rotation, 
                                                   self.camera_pos, self.zoom_angle)
                
                # Write frame
                bgr_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr_frame)
                
                frame_count += 1
                
                # Update progress
                if self.progress_callback and frame_count % 5 == 0:
                    elapsed = time.time() - start_time
                    fps_current = frame_count / elapsed if elapsed > 0 else 0
                    eta = (total_frames - frame_count) / fps_current if fps_current > 0 else 0
                    
                    self.progress_callback(frame_count, total_frames, fps_current, eta)
        
        finally:
            cap.release()
            writer.release()
        
        if self.cancelled:
            # Remove partial output file
            try:
                os.remove(self.output_path)
            except:
                pass
            return False
        
        # Final progress update
        if self.progress_callback:
            total_time = time.time() - start_time
            avg_fps = total_frames / total_time if total_time > 0 else 0
            self.progress_callback(total_frames, total_frames, avg_fps, 0)
        
        return os.path.exists(self.output_path)

def main():
    """Run the GUI application"""
    print("Starting Video 3D Gradient Processor GUI...")
    
    # Check dependencies
    missing_deps = []
    try:
        import matplotlib
        import cv2
        import numpy
    except ImportError as e:
        missing_deps.append(str(e))
    
    if missing_deps:
        print("Missing dependencies:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\nInstall with: pip install opencv-python numpy matplotlib")
        sys.exit(1)
    
    # Create and run GUI
    root = tk.Tk()
    app = VideoGradientGUI(root)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nGUI closed by user")

if __name__ == "__main__":
    main()
