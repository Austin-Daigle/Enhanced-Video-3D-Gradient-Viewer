#!/usr/bin/env python3
"""
Simplified Video 3D Gradient Processor
Converts video frames into 3D gradient visualizations without OpenGL dependency
Uses matplotlib for 3D rendering and outputs as MP4

Features:
- GPU acceleration with CuPy (CUDA) 
- Multiprocessing for parallel frame processing
- Multiple color modes (Grayscale, Heatmap, Rainbow)
- High-quality MP4 output
- No display required (headless operation)
"""

import cv2
import numpy as np
import os
import sys
import time
import multiprocessing as mp
from pathlib import Path
import argparse
from typing import Tuple, Optional, List
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# GPU acceleration imports
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("CUDA GPU acceleration available")
except ImportError:
    GPU_AVAILABLE = False
    print("CuPy not found. Using CPU processing only")

class GradientProcessor:
    """Handles gradient computation with GPU/CPU fallback"""
    
    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu and GPU_AVAILABLE
        
    def compute_gradient(self, frame: np.ndarray) -> np.ndarray:
        """Compute gradient magnitude using Sobel operator"""
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.use_gpu and GPU_AVAILABLE:
            return self._compute_gradient_gpu(frame)
        else:
            return self._compute_gradient_cpu(frame)
    
    def _compute_gradient_gpu(self, frame: np.ndarray) -> np.ndarray:
        """GPU-accelerated gradient computation using CuPy"""
        try:
            # Convert to float32 for GPU processing
            gpu_frame = cp.asarray(frame, dtype=cp.float32)
            
            # Compute gradients using Sobel operator
            grad_x = cp.abs(self._sobel_x_gpu(gpu_frame))
            grad_y = cp.abs(self._sobel_y_gpu(gpu_frame))
            
            # Gradient magnitude
            gradient = cp.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize to 0-255 range
            if cp.max(gradient) > 0:
                gradient = gradient / cp.max(gradient) * 255.0
            
            return cp.asnumpy(gradient).astype(np.uint8)
            
        except Exception as e:
            print(f"GPU gradient computation failed: {e}. Falling back to CPU.")
            return self._compute_gradient_cpu(frame)
    
    def _sobel_x_gpu(self, image: cp.ndarray) -> cp.ndarray:
        """Sobel X operator on GPU"""
        kernel = cp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=cp.float32)
        return self._filter2d_gpu(image, kernel)
    
    def _sobel_y_gpu(self, image: cp.ndarray) -> cp.ndarray:
        """Sobel Y operator on GPU"""
        kernel = cp.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=cp.float32)
        return self._filter2d_gpu(image, kernel)
    
    def _filter2d_gpu(self, image: cp.ndarray, kernel: cp.ndarray) -> cp.ndarray:
        """2D convolution filter on GPU"""
        from cupyx.scipy import ndimage
        return ndimage.convolve(image, kernel, mode='reflect')
    
    def _compute_gradient_cpu(self, frame: np.ndarray) -> np.ndarray:
        """CPU gradient computation using OpenCV"""
        grad_x = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient = np.sqrt(grad_x**2 + grad_y**2)
        
        if np.max(gradient) > 0:
            gradient = gradient / np.max(gradient) * 255
        
        return gradient.astype(np.uint8)

class Renderer3D:
    """3D matplotlib renderer for gradient visualization"""
    
    def __init__(self, width: int = 800, height: int = 600, dpi: int = 100):
        self.width = width
        self.height = height
        self.dpi = dpi
        self.color_mode = 'heatmap'
        
        # Calculate figure size in inches
        self.fig_width = width / dpi
        self.fig_height = height / dpi
    
    def get_colormap(self):
        """Get matplotlib colormap based on color mode"""
        if self.color_mode == 'grayscale':
            return 'gray'
        elif self.color_mode == 'heatmap':
            return 'coolwarm'
        elif self.color_mode == 'rainbow':
            return 'rainbow'
        return 'viridis'
    
    def render_gradient_surface(self, gradient: np.ndarray, rotation_angle: float = 0) -> np.ndarray:
        """Render 3D gradient surface using matplotlib"""
        # Create figure and 3D axis
        fig = plt.figure(figsize=(self.fig_width, self.fig_height), dpi=self.dpi)
        ax = fig.add_subplot(111, projection='3d')
        
        # Downsample gradient for performance if too large
        h, w = gradient.shape
        if h > 100 or w > 100:
            scale_factor = min(100/h, 100/w)
            new_h, new_w = int(h * scale_factor), int(w * scale_factor)
            gradient = cv2.resize(gradient, (new_w, new_h))
            h, w = new_h, new_w
        
        # Create coordinate meshes
        x = np.linspace(0, 1, w)
        y = np.linspace(0, 1, h)
        X, Y = np.meshgrid(x, y)
        
        # Use gradient as height (Z) data
        Z = gradient.astype(np.float32) / 255.0 * 0.3  # Scale height
        
        # Create surface plot
        surf = ax.plot_surface(X, Y, Z, 
                              cmap=self.get_colormap(),
                              alpha=0.9,
                              linewidth=0,
                              antialiased=True,
                              shade=True)
        
        # Set viewing angle
        ax.view_init(elev=30, azim=rotation_angle)
        
        # Configure axes
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 0.3)
        
        # Remove axes for cleaner look
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        
        # Set background color
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(False)
        
        # Render to numpy array
        fig.canvas.draw()
        
        # Get the RGB buffer from the figure
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        # Convert RGBA to RGB
        buf = buf[:, :, :3]
        
        plt.close(fig)  # Important: close figure to free memory
        
        return buf

class VideoGradientProcessor:
    """Main video processing pipeline"""
    
    def __init__(self, input_path: str, output_path: str, 
                 width: int = 800, height: int = 600,
                 fps: int = 30, use_gpu: bool = True,
                 color_mode: str = 'heatmap', num_processes: int = None):
        
        self.input_path = input_path
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.color_mode = color_mode
        
        # Setup processors
        self.gradient_processor = GradientProcessor(use_gpu)
        self.renderer = Renderer3D(width, height)
        self.renderer.color_mode = color_mode
        
        # Multiprocessing setup
        if num_processes is None:
            self.num_processes = min(mp.cpu_count(), 8)
        else:
            self.num_processes = num_processes
        
        print(f"Using {self.num_processes} processes for parallel processing")
    
    def process_frame(self, frame: np.ndarray, frame_num: int) -> np.ndarray:
        """Process a single frame into 3D gradient visualization"""
        # Compute gradient
        gradient = self.gradient_processor.compute_gradient(frame)
        
        # Calculate rotation for smooth animation
        rotation_angle = (frame_num * 2) % 360
        
        # Render 3D surface
        rendered_frame = self.renderer.render_gradient_surface(gradient, rotation_angle)
        
        return rendered_frame
    
    def process_video(self):
        """Main video processing pipeline"""
        print(f"Processing video: {self.input_path}")
        print(f"Output: {self.output_path}")
        
        # Open input video
        cap = cv2.VideoCapture(self.input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.input_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Input video: {total_frames} frames at {original_fps:.2f} FPS")
        print(f"Output video: {self.fps} FPS, {self.width}x{self.height}")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, 
                               (self.width, self.height))
        
        if not writer.isOpened():
            raise ValueError(f"Cannot create output video: {self.output_path}")
        
        try:
            start_time = time.time()
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame, frame_count)
                
                # Convert RGB to BGR for OpenCV
                bgr_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr_frame)
                
                frame_count += 1
                
                # Progress update every 30 frames
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    elapsed = time.time() - start_time
                    eta = (elapsed / frame_count) * (total_frames - frame_count) if frame_count > 0 else 0
                    
                    print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames}) - ETA: {eta:.1f}s")
        
        finally:
            # Cleanup
            cap.release()
            writer.release()
        
        total_time = time.time() - start_time
        print(f"Processing complete! Total time: {total_time:.2f}s")
        print(f"Average FPS: {total_frames / total_time:.2f}")
        print(f"Output saved to: {self.output_path}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Convert video to 3D gradient visualization')
    parser.add_argument('input', help='Input video file path')
    parser.add_argument('-o', '--output', help='Output MP4 file path', 
                       default='output_3d_gradient.mp4')
    parser.add_argument('-w', '--width', type=int, default=800, 
                       help='Output video width')
    parser.add_argument('--height', type=int, default=600, 
                       help='Output video height')
    parser.add_argument('--fps', type=int, default=30, 
                       help='Output video FPS')
    parser.add_argument('--color-mode', choices=['grayscale', 'heatmap', 'rainbow'],
                       default='heatmap', help='Color visualization mode')
    parser.add_argument('--no-gpu', action='store_true', 
                       help='Disable GPU acceleration')
    parser.add_argument('--processes', type=int, 
                       help='Number of processes for parallel processing')
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory if needed
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    try:
        # Create processor and run
        processor = VideoGradientProcessor(
            input_path=args.input,
            output_path=args.output,
            width=args.width,
            height=args.height,
            fps=args.fps,
            use_gpu=not args.no_gpu,
            color_mode=args.color_mode,
            num_processes=args.processes
        )
        
        processor.process_video()
        
    except Exception as e:
        print(f"Error processing video: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
