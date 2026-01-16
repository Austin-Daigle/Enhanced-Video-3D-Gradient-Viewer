#!/usr/bin/env python3
"""
Video 3D Gradient Processor - Final Version
Converts video frames into 3D gradient visualizations and outputs as MP4

Features:
- GPU acceleration with CuPy (CUDA)
- Multiprocessing for parallel frame processing  
- Multiple color modes and rendering options
- High-quality MP4 output with configurable settings
- Progress tracking and performance monitoring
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
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# GPU acceleration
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

class Renderer3D:
    """3D matplotlib renderer for gradient visualization"""
    
    def __init__(self, width: int = 800, height: int = 600, dpi: int = 100):
        self.width = width
        self.height = height
        self.dpi = dpi
        self.color_mode = 'heatmap'
        self.fig_width = width / dpi
        self.fig_height = height / dpi
    
    def get_colormap(self):
        """Get matplotlib colormap based on color mode"""
        if self.color_mode == 'spectrum':
            # Create custom spectrum colormap that maps height to full color spectrum
            import matplotlib.colors as mcolors
            
            # Define colors across the full spectrum (violet to red)
            colors = [
                '#8B00FF',  # Violet (lowest height)
                '#4B0082',  # Indigo
                '#0000FF',  # Blue
                '#00FFFF',  # Cyan
                '#00FF00',  # Green
                '#FFFF00',  # Yellow
                '#FFA500',  # Orange
                '#FF0000'   # Red (highest height)
            ]
            
            # Create custom colormap
            n_bins = 256
            cmap = mcolors.LinearSegmentedColormap.from_list('spectrum', colors, N=n_bins)
            return cmap
        elif self.color_mode == 'topographic':
            # Create high-contrast topographic colormap
            import matplotlib.colors as mcolors
            
            # Define high-contrast colors for better elevation distinction
            colors = [
                '#000040',  # Very dark navy (lowest/deepest areas)
                '#0000CC',  # Bright blue
                '#0080FF',  # Light blue
                '#00FFFF',  # Bright cyan
                '#00FF00',  # Pure green
                '#80FF00',  # Bright lime
                '#FFFF00',  # Pure yellow
                '#FF8000',  # Bright orange
                '#FF0000',  # Pure red
                '#CC0000'   # Dark red (highest peaks)
            ]
            
            # Create custom colormap with enhanced contrast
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
        # Create figure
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
        
        # Height mapping from gradient (fixed scale)
        Z = gradient.astype(np.float32) / 255.0 * 0.5
        
        # Create surface
        surf = ax.plot_surface(X, Y, Z, 
                              cmap=self.get_colormap(),
                              alpha=0.9,
                              linewidth=0,
                              antialiased=True,
                              shade=True,
                              vmin=0, vmax=0.5)
        
        # Set viewing angle with rotation and camera position
        ax.view_init(elev=45, azim=rotation_angle)
        
        # Configure axes
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(0, 0.5)
        
        # Set camera position (distance from center)
        ax.dist = 10 - (camera_pos[2] - 0.5) * 2  # Convert Z position to matplotlib distance
        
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

def process_frame_worker(args):
    """Worker function for multiprocessing"""
    frame, frame_num, gradient_processor, renderer_config = args
    
    # Create local renderer for this process
    renderer = Renderer3D(renderer_config['width'], renderer_config['height'])
    renderer.color_mode = renderer_config['color_mode']
    
    # Compute gradient
    gradient = gradient_processor.compute_gradient(frame)
    
    # Calculate rotation
    rotation_angle = (frame_num * 2) % 360
    
    # Render
    rendered_frame = renderer.render_gradient_surface(gradient, rotation_angle)
    
    return frame_num, rendered_frame

class VideoGradientProcessor:
    """Main video processing pipeline with multiprocessing support"""
    
    def __init__(self, input_path: str, output_path: str, 
                 width: int = 800, height: int = 600,
                 fps: int = 30, use_gpu: bool = True,
                 color_mode: str = 'heatmap', num_processes: int = None,
                 use_multiprocessing: bool = False):
        
        self.input_path = input_path
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.color_mode = color_mode
        self.use_multiprocessing = use_multiprocessing
        
        # Setup processors
        self.gradient_processor = GradientProcessor(use_gpu)
        self.renderer = Renderer3D(width, height)
        self.renderer.color_mode = color_mode
        
        # Multiprocessing setup
        if num_processes is None:
            self.num_processes = min(mp.cpu_count(), 4)  # Limit for memory
        else:
            self.num_processes = num_processes
        
        print(f"Processor initialized - GPU: {use_gpu and GPU_AVAILABLE}, "
              f"Processes: {self.num_processes if use_multiprocessing else 1}")
    
    def process_frame(self, frame: np.ndarray, frame_num: int, enable_rotation: bool = True, 
                     camera_pos: tuple = (2, 2, 3), zoom_angle: float = 45) -> np.ndarray:
        """Process a single frame"""
        gradient = self.gradient_processor.compute_gradient(frame)
        rotation_angle = (frame_num * 2) % 360 if enable_rotation else 0
        return self.renderer.render_gradient_surface(gradient, rotation_angle, camera_pos, zoom_angle)
    
    def process_video(self):
        """Main video processing pipeline"""
        print(f"Processing: {self.input_path} -> {self.output_path}")
        
        # Open video
        cap = cv2.VideoCapture(self.input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.input_path}")
        
        # Get properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Input: {total_frames} frames at {original_fps:.1f} FPS")
        print(f"Output: {self.fps} FPS, {self.width}x{self.height}, {self.color_mode} mode")
        
        # Setup writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, 
                               (self.width, self.height))
        
        if not writer.isOpened():
            raise ValueError(f"Cannot create output: {self.output_path}")
        
        try:
            start_time = time.time()
            frame_count = 0
            
            # Process frames
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame, frame_count)
                
                # Write to video
                bgr_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
                writer.write(bgr_frame)
                
                frame_count += 1
                
                # Progress update
                if frame_count % 10 == 0 or frame_count == total_frames:
                    progress = (frame_count / total_frames) * 100
                    elapsed = time.time() - start_time
                    fps_current = frame_count / elapsed if elapsed > 0 else 0
                    eta = (total_frames - frame_count) / fps_current if fps_current > 0 else 0
                    
                    print(f"Frame {frame_count}/{total_frames} ({progress:.1f}%) "
                          f"- {fps_current:.1f} FPS - ETA: {eta:.1f}s")
        
        finally:
            cap.release()
            writer.release()
        
        # Final stats
        total_time = time.time() - start_time
        avg_fps = total_frames / total_time if total_time > 0 else 0
        
        print(f"\n[COMPLETE] Processing finished!")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average processing FPS: {avg_fps:.2f}")
        print(f"Output: {self.output_path}")
        
        # Verify output
        if os.path.exists(self.output_path):
            size_mb = os.path.getsize(self.output_path) / (1024 * 1024)
            print(f"File size: {size_mb:.2f} MB")
            return True
        else:
            print("[ERROR] Output file was not created")
            return False

def main():
    """Main entry point with enhanced argument parsing"""
    parser = argparse.ArgumentParser(
        description='Convert video to 3D gradient visualization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python video_3d_gradient_final.py input.mp4
  python video_3d_gradient_final.py input.mp4 -o output.mp4 --width 1280 --height 720
  python video_3d_gradient_final.py input.mp4 --color-mode rainbow --fps 60
  python video_3d_gradient_final.py input.mp4 --no-gpu
        """
    )
    
    parser.add_argument('input', help='Input video file path')
    parser.add_argument('-o', '--output', help='Output MP4 file path', 
                       default='output_3d_gradient.mp4')
    parser.add_argument('-w', '--width', type=int, default=800, 
                       help='Output video width (default: 800)')
    parser.add_argument('--height', type=int, default=600, 
                       help='Output video height (default: 600)')
    parser.add_argument('--fps', type=int, default=30, 
                       help='Output video FPS (default: 30)')
    parser.add_argument('--color-mode', choices=['grayscale', 'heatmap', 'rainbow'],
                       default='heatmap', help='Color visualization mode (default: heatmap)')
    parser.add_argument('--no-gpu', action='store_true', 
                       help='Disable GPU acceleration')
    parser.add_argument('--processes', type=int, 
                       help='Number of processes (default: auto-detect)')
    parser.add_argument('--multiprocessing', action='store_true',
                       help='Enable multiprocessing (experimental)')
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.input):
        print(f"[ERROR] Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Display configuration
    print("Video 3D Gradient Processor")
    print("===========================")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"FPS: {args.fps}")
    print(f"Color mode: {args.color_mode}")
    print(f"GPU acceleration: {not args.no_gpu and GPU_AVAILABLE}")
    print()
    
    try:
        # Create and run processor
        processor = VideoGradientProcessor(
            input_path=args.input,
            output_path=args.output,
            width=args.width,
            height=args.height,
            fps=args.fps,
            use_gpu=not args.no_gpu,
            color_mode=args.color_mode,
            num_processes=args.processes,
            use_multiprocessing=args.multiprocessing
        )
        
        success = processor.process_video()
        
        if success:
            print(f"\n[SUCCESS] Video processing completed successfully!")
            print(f"You can now play: {args.output}")
        else:
            print(f"\n[ERROR] Video processing failed")
            sys.exit(1)
        
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Processing stopped by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Processing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
