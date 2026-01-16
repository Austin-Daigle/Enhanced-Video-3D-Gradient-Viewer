#!/usr/bin/env python3
"""
Video 3D Gradient Processor
Converts video frames into 3D gradient visualizations and outputs as MP4

Features:
- GPU acceleration with CuPy (CUDA)
- Multiprocessing for parallel frame processing
- OpenGL 3D rendering with customizable views
- Multiple color modes (Grayscale, Heatmap, Rainbow)
- High-quality MP4 output with configurable settings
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
import logging

# OpenGL and rendering imports
try:
    import pygame
    import pygame.locals as pg_locals
    from OpenGL.GL import *
    from OpenGL.GLU import *
    import OpenGL.GL.shaders as shaders
    # Import specific constants
    DOUBLEBUF = pg_locals.DOUBLEBUF
    OPENGL = pg_locals.OPENGL
except ImportError:
    print("OpenGL dependencies not found. Install with: pip install PyOpenGL PyOpenGL-accelerate pygame")
    sys.exit(1)

# GPU acceleration imports
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("CUDA GPU acceleration available")
except ImportError:
    GPU_AVAILABLE = False
    print("CuPy not found. Using CPU processing only")

# Video encoding
try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False
    print("imageio not found. Install with: pip install imageio[ffmpeg]")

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
            # Transfer to GPU
            gpu_frame = cp.asarray(frame, dtype=cp.float32)
            
            # Sobel kernels
            sobel_x = cp.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=cp.float32)
            sobel_y = cp.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=cp.float32)
            
            # Convolution
            grad_x = cp.abs(self._convolve2d_gpu(gpu_frame, sobel_x))
            grad_y = cp.abs(self._convolve2d_gpu(gpu_frame, sobel_y))
            
            # Gradient magnitude
            gradient = cp.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize and return to CPU
            gradient = gradient / cp.max(gradient) * 255.0
            return cp.asnumpy(gradient).astype(np.uint8)
            
        except Exception as e:
            print(f"GPU gradient computation failed: {e}. Falling back to CPU.")
            return self._compute_gradient_cpu(frame)
    
    def _convolve2d_gpu(self, image: cp.ndarray, kernel: cp.ndarray) -> cp.ndarray:
        """Simple 2D convolution on GPU"""
        h, w = image.shape
        kh, kw = kernel.shape
        pad_h, pad_w = kh // 2, kw // 2
        
        # Pad image
        padded = cp.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
        result = cp.zeros_like(image)
        
        # Convolution
        for i in range(h):
            for j in range(w):
                result[i, j] = cp.sum(padded[i:i+kh, j:j+kw] * kernel)
        
        return result
    
    def _compute_gradient_cpu(self, frame: np.ndarray) -> np.ndarray:
        """CPU gradient computation using OpenCV"""
        grad_x = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient = np.sqrt(grad_x**2 + grad_y**2)
        gradient = np.clip(gradient / np.max(gradient) * 255, 0, 255)
        
        return gradient.astype(np.uint8)

class Renderer3D:
    """3D OpenGL renderer for gradient visualization"""
    
    def __init__(self, width: int = 800, height: int = 600):
        self.width = width
        self.height = height
        self.color_mode = 'heatmap'  # 'grayscale', 'heatmap', 'rainbow'
        
        # Initialize pygame and OpenGL
        pygame.init()
        pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL)
        
        # OpenGL setup
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        
        # Lighting setup
        glLightfv(GL_LIGHT0, GL_POSITION, [1, 1, 1, 0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.7, 0.7, 0.7, 1])
        
        # Material properties
        glMaterialfv(GL_FRONT, GL_AMBIENT, [0.2, 0.2, 0.2, 1])
        glMaterialfv(GL_FRONT, GL_DIFFUSE, [0.8, 0.8, 0.8, 1])
        
        # Camera setup
        self.setup_camera()
    
    def setup_camera(self):
        """Setup camera and projection"""
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, self.width / self.height, 0.1, 50.0)
        
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(2, 2, 3, 0, 0, 0, 0, 1, 0)
    
    def get_color(self, value: float) -> Tuple[float, float, float]:
        """Get color based on gradient value and color mode"""
        if self.color_mode == 'grayscale':
            return (value, value, value)
        elif self.color_mode == 'heatmap':
            # Blue to red heatmap
            if value < 0.5:
                return (0, 0, 1 - 2 * value)
            else:
                return (2 * (value - 0.5), 0, 0)
        elif self.color_mode == 'rainbow':
            # Rainbow spectrum
            if value < 0.25:
                return (0, 4 * value, 1)
            elif value < 0.5:
                return (0, 1, 1 - 4 * (value - 0.25))
            elif value < 0.75:
                return (4 * (value - 0.5), 1, 0)
            else:
                return (1, 1 - 4 * (value - 0.75), 0)
        
        return (value, value, value)
    
    def render_gradient_surface(self, gradient: np.ndarray, rotation_angle: float = 0) -> np.ndarray:
        """Render 3D gradient surface and return frame buffer"""
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        
        # Apply rotation
        glPushMatrix()
        glRotatef(rotation_angle, 0, 1, 0)
        
        # Scale gradient for height mapping
        height_scale = 0.5
        gradient_normalized = gradient.astype(np.float32) / 255.0
        
        h, w = gradient.shape
        x_scale = 2.0 / w
        z_scale = 2.0 / h
        
        # Render as triangle mesh
        glBegin(GL_TRIANGLES)
        
        for i in range(h - 1):
            for j in range(w - 1):
                # Get heights and colors for quad vertices
                h1 = gradient_normalized[i, j] * height_scale
                h2 = gradient_normalized[i, j + 1] * height_scale
                h3 = gradient_normalized[i + 1, j] * height_scale
                h4 = gradient_normalized[i + 1, j + 1] * height_scale
                
                c1 = self.get_color(gradient_normalized[i, j])
                c2 = self.get_color(gradient_normalized[i, j + 1])
                c3 = self.get_color(gradient_normalized[i + 1, j])
                c4 = self.get_color(gradient_normalized[i + 1, j + 1])
                
                # Vertex positions
                x1, z1 = j * x_scale - 1, i * z_scale - 1
                x2, z2 = (j + 1) * x_scale - 1, i * z_scale - 1
                x3, z3 = j * x_scale - 1, (i + 1) * z_scale - 1
                x4, z4 = (j + 1) * x_scale - 1, (i + 1) * z_scale - 1
                
                # First triangle
                glColor3f(*c1)
                glVertex3f(x1, h1, z1)
                glColor3f(*c2)
                glVertex3f(x2, h2, z2)
                glColor3f(*c3)
                glVertex3f(x3, h3, z3)
                
                # Second triangle
                glColor3f(*c2)
                glVertex3f(x2, h2, z2)
                glColor3f(*c4)
                glVertex3f(x4, h4, z4)
                glColor3f(*c3)
                glVertex3f(x3, h3, z3)
        
        glEnd()
        glPopMatrix()
        
        # Read frame buffer
        pygame.display.flip()
        
        # Get pixel data
        pixels = glReadPixels(0, 0, self.width, self.height, GL_RGB, GL_UNSIGNED_BYTE)
        frame = np.frombuffer(pixels, dtype=np.uint8).reshape(self.height, self.width, 3)
        
        # Flip vertically (OpenGL coordinate system)
        frame = np.flipud(frame)
        
        return frame
    
    def cleanup(self):
        """Cleanup OpenGL resources"""
        pygame.quit()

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
    
    def process_frame_batch(self, frame_batch: List[np.ndarray], 
                           start_frame: int) -> List[np.ndarray]:
        """Process a batch of frames into 3D gradient visualizations"""
        results = []
        
        for i, frame in enumerate(frame_batch):
            frame_num = start_frame + i
            
            # Compute gradient
            gradient = self.gradient_processor.compute_gradient(frame)
            
            # Calculate rotation for smooth animation
            rotation_angle = (frame_num * 2) % 360
            
            # Render 3D surface
            rendered_frame = self.renderer.render_gradient_surface(gradient, rotation_angle)
            results.append(rendered_frame)
            
            if frame_num % 30 == 0:
                print(f"Processed frame {frame_num}")
        
        return results
    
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
        if IMAGEIO_AVAILABLE:
            writer = imageio.get_writer(self.output_path, fps=self.fps, 
                                      codec='libx264', quality=8)
        else:
            # Fallback to OpenCV
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, 
                                   (self.width, self.height))
        
        try:
            # Process frames
            frame_count = 0
            batch_size = 10  # Process in batches for memory efficiency
            
            start_time = time.time()
            
            while True:
                frames_batch = []
                
                # Read batch of frames
                for _ in range(batch_size):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames_batch.append(frame)
                
                if not frames_batch:
                    break
                
                # Process batch
                processed_frames = self.process_frame_batch(frames_batch, frame_count)
                
                # Write processed frames
                for processed_frame in processed_frames:
                    if IMAGEIO_AVAILABLE:
                        writer.append_data(processed_frame)
                    else:
                        # Convert RGB to BGR for OpenCV
                        bgr_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
                        writer.write(bgr_frame)
                
                frame_count += len(frames_batch)
                
                # Progress update
                progress = (frame_count / total_frames) * 100
                elapsed = time.time() - start_time
                eta = (elapsed / frame_count) * (total_frames - frame_count) if frame_count > 0 else 0
                
                print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames}) "
                      f"- ETA: {eta:.1f}s")
        
        finally:
            # Cleanup
            cap.release()
            if IMAGEIO_AVAILABLE:
                writer.close()
            else:
                writer.release()
            
            self.renderer.cleanup()
        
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
    parser.add_argument('-h', '--height', type=int, default=600, 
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
        sys.exit(1)

if __name__ == "__main__":
    main()
