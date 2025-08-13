#!/usr/bin/env python3
"""
Number Recognition Script for Game Assets
Identifies numbers in example.png using template matching with digit templates (0-9.png)
GPU-accelerated with CPU fallback for cross-platform compatibility
"""

import os
import time
from enum import Enum

import cv2
import numpy as np
from loguru import logger


class ComputeDevice(Enum):
    """Available compute devices."""

    CPU = "CPU"
    CUDA = "CUDA"


class DeviceManager:
    """Manages GPU/CPU device selection and OpenCV backend configuration."""

    def __init__(self):
        self.device = ComputeDevice.CPU
        self.cuda_available = False
        self._initialize_device()

    def _initialize_device(self) -> None:
        """Initialize the best available compute device."""
        logger.debug("Initializing compute device...")
        # Check if CUDA support is available
        try:
            cuda_device_count = cv2.cuda.getCudaEnabledDeviceCount()
            if cuda_device_count > 0:
                self.cuda_available = True
                self.device = ComputeDevice.CUDA
                logger.info(f"CUDA devices found: {cuda_device_count}")
                logger.info("Using GPU acceleration (CUDA)")
            else:
                logger.info("No CUDA devices found, using CPU")
        except Exception as e:
            logger.warning(f"CUDA not available: {e}")
            logger.info("Using CPU")

    def is_cuda_available(self) -> bool:
        """Check if CUDA is available."""
        return self.cuda_available

    def get_device(self) -> ComputeDevice:
        """Get current compute device."""
        return self.device


class NumberRecognizer:
    def __init__(self, assets_path: str = "assets", example_image_path: str = "examples"):
        """Initialize the number recognizer with asset templates."""
        self.assets_path = assets_path
        self.example_image_path = example_image_path
        self.digit_templates = {}
        self.comma_template = None
        self.device_manager = DeviceManager()

        # GPU memory management
        self.gpu_digit_templates = {}
        self.gpu_comma_template = None

        self.load_templates()

    def load_templates(self) -> None:
        """Load digit templates (0-9) and comma template."""
        logger.debug("Loading digit and comma templates...")
        # Load digit templates
        for digit in range(10):
            template_path = os.path.join(self.assets_path, f"{digit}.png")
            if os.path.exists(template_path):
                template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
                if template is not None:
                    self.digit_templates[digit] = template

                    # Upload to GPU if CUDA is available
                    if self.device_manager.is_cuda_available():
                        try:
                            gpu_template = cv2.cuda_GpuMat()
                            gpu_template.upload(template)
                            self.gpu_digit_templates[digit] = gpu_template
                        except Exception as e:
                            logger.warning(f"Failed to upload template {digit} to GPU: {e}")

                    logger.debug(f"Loaded template for digit {digit}")

        # Load comma template
        comma_path = os.path.join(self.assets_path, "comma.png")
        if os.path.exists(comma_path):
            self.comma_template = cv2.imread(comma_path, cv2.IMREAD_GRAYSCALE)

            # Upload to GPU if CUDA is available
            if self.device_manager.is_cuda_available() and self.comma_template is not None:
                try:
                    gpu_comma = cv2.cuda_GpuMat()
                    gpu_comma.upload(self.comma_template)
                    self.gpu_comma_template = gpu_comma
                except Exception as e:
                    logger.warning(f"Failed to upload comma template to GPU: {e}")

            logger.debug("Loaded comma template")

        gpu_info = (
            f" ({len(self.gpu_digit_templates)} on GPU)"
            if self.device_manager.is_cuda_available()
            else ""
        )
        logger.info(f"Total templates loaded: {len(self.digit_templates)} digits + comma{gpu_info}")

    def cleanup_gpu_memory(self) -> None:
        """Clean up GPU memory by releasing all GPU matrices."""
        if self.device_manager.is_cuda_available():
            # Clear GPU templates
            self.gpu_digit_templates.clear()
            self.gpu_comma_template = None
            logger.debug("GPU memory cleaned up")

    def __del__(self):
        """Destructor to ensure GPU memory is cleaned up."""
        try:
            self.cleanup_gpu_memory()
        except Exception:
            pass  # Ignore errors during cleanup

    def find_matches_fast(
        self,
        image: np.ndarray,
        template: np.ndarray,
        threshold: float = 0.8,
        gpu_image: cv2.cuda_GpuMat | None = None,
        gpu_template: cv2.cuda_GpuMat | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        """Find all matches of template in image using template matching with GPU acceleration."""
        logger.debug(f"Finding matches with threshold {threshold}")
        if template is None:
            return []

        # Use GPU acceleration if available and GPU matrices are provided
        if (
            self.device_manager.is_cuda_available()
            and gpu_image is not None
            and gpu_template is not None
        ):
            try:
                return self._find_matches_gpu(gpu_image, gpu_template, template.shape, threshold)
            except Exception as e:
                logger.warning(f"GPU template matching failed, falling back to CPU: {e}")
                # Fall back to CPU processing

        # CPU template matching
        result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)

        # Find locations where matching exceeds threshold
        locations = np.where(result >= threshold)
        matches = []

        h, w = template.shape
        for pt in zip(*locations[::-1], strict=False):  # Switch x and y coordinates
            confidence = result[pt[1], pt[0]]  # Get confidence from result matrix
            matches.append((pt[0], pt[1], w, h, confidence))  # x, y, width, height, confidence

        # Simple distance-based filtering instead of complex NMS
        filtered_matches = self.filter_close_matches(matches, min_distance=8)
        logger.debug(f"Found {len(filtered_matches)} matches after filtering")
        return filtered_matches

    def _find_matches_gpu(
        self,
        gpu_image: cv2.cuda_GpuMat,
        gpu_template: cv2.cuda_GpuMat,
        template_shape: tuple[int, int],
        threshold: float,
    ) -> list[tuple[int, int, int, int, float]]:
        """GPU-accelerated template matching using CUDA."""
        # Create GPU result matrix
        gpu_result = cv2.cuda_GpuMat()

        # Perform GPU template matching
        cv2.cuda.matchTemplate(gpu_image, gpu_template, cv2.TM_CCOEFF_NORMED, gpu_result)

        # Download result back to CPU for processing
        result = gpu_result.download()

        # Find locations where matching exceeds threshold
        locations = np.where(result >= threshold)
        matches = []

        h, w = template_shape
        for pt in zip(*locations[::-1], strict=False):  # Switch x and y coordinates
            confidence = result[pt[1], pt[0]]  # Get confidence from result matrix
            matches.append((pt[0], pt[1], w, h, confidence))  # x, y, width, height, confidence

        return self.filter_close_matches(matches, min_distance=8)

    def filter_close_matches(
        self, matches: list[tuple[int, int, int, int, float]], min_distance: int = 8
    ) -> list[tuple[int, int, int, int, float]]:
        """Fast filtering of matches that are too close to each other."""
        if not matches:
            return []

        # Sort by confidence (highest first)
        matches.sort(key=lambda x: x[4], reverse=True)

        filtered = []
        for match in matches:
            x, y = match[0], match[1]
            # Check if too close to any already accepted match
            too_close = any(
                abs(x - existing[0]) < min_distance and abs(y - existing[1]) < min_distance
                for existing in filtered
            )
            if not too_close:
                filtered.append(match)

        return filtered

    def _load_and_validate_image(self, image_path: str) -> np.ndarray:
        """Load and validate the input image."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        logger.info(f"Processing image: {image_path}")
        logger.info(f"Image dimensions: {image.shape}")
        logger.info(f"Using device: {self.device_manager.get_device().value}")
        return image

    def _upload_image_to_gpu(self, image: np.ndarray) -> cv2.cuda_GpuMat | None:
        """Upload image to GPU if available."""
        if not self.device_manager.is_cuda_available():
            return None

        try:
            gpu_image = cv2.cuda_GpuMat()
            gpu_image.upload(image)
            logger.debug("Image uploaded to GPU")
            return gpu_image
        except Exception as e:
            logger.warning(f"Failed to upload image to GPU: {e}")
            return None

    def _detect_all_digits(
        self, image: np.ndarray, gpu_image: cv2.cuda_GpuMat | None, threshold: float
    ) -> list[dict]:
        """Detect all digits in the image."""
        logger.debug("Detecting digits in image...")
        all_detections = []
        for digit, template in self.digit_templates.items():
            gpu_template = (
                self.gpu_digit_templates.get(digit)
                if self.device_manager.is_cuda_available()
                else None
            )
            matches = self.find_matches_fast(image, template, threshold, gpu_image, gpu_template)
            for match in matches:
                x, y, w, h, confidence = match
                all_detections.append(
                    {
                        "digit": digit,
                        "x": x,
                        "y": y,
                        "width": w,
                        "height": h,
                        "confidence": confidence,
                    }
                )
        logger.debug(f"Total detections found: {len(all_detections)}")
        return all_detections

    def _filter_overlapping_detections(self, detections: list[dict]) -> list[dict]:
        """Remove overlapping detections, keeping highest confidence."""
        logger.debug(f"Filtering {len(detections)} overlapping detections...")
        detections.sort(key=lambda d: d["x"])
        filtered = []

        for detection in detections:
            is_duplicate = False
            for existing in filtered:
                if (
                    abs(detection["x"] - existing["x"]) <= 5
                    and abs(detection["y"] - existing["y"]) <= 5
                ):
                    if detection["confidence"] > existing["confidence"]:
                        filtered.remove(existing)
                        filtered.append(detection)
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered.append(detection)

        filtered_sorted = sorted(filtered, key=lambda d: d["x"])
        logger.debug(f"After filtering: {len(filtered_sorted)} detections remain")
        return filtered_sorted

    def recognize_number(self, image_path: str, threshold: float = 0.8) -> str:
        """Recognize the complete number from the example image."""
        logger.debug(f"Starting number recognition with threshold {threshold}")
        start_time = time.time()

        image = self._load_and_validate_image(image_path)
        gpu_image = self._upload_image_to_gpu(image)
        all_detections = self._detect_all_digits(image, gpu_image, threshold)

        if not all_detections:
            logger.warning("No digits detected!")
            return ""

        filtered_detections = self._filter_overlapping_detections(all_detections)

        # Build result string
        result_digits = []
        for detection in filtered_detections:
            result_digits.append(str(detection["digit"]))
            logger.debug(
                f"Found digit {detection['digit']} at ({detection['x']}, {detection['y']}) "
                f"with confidence {detection['confidence']:.3f}"
            )

        result = "".join(result_digits)

        # Print timing
        processing_time_ms = (time.time() - start_time) * 1000
        device_info = f"({self.device_manager.get_device().value})"
        logger.info(f"Recognition completed in {processing_time_ms:.1f}ms {device_info}")

        return result

    def recognize_with_multiple_thresholds(self, image_path: str) -> str:
        """Try recognition with multiple thresholds to find the best result."""
        thresholds = [0.9, 0.8, 0.7, 0.6, 0.5]

        for threshold in thresholds:
            logger.info(f"Trying threshold: {threshold}")
            result = self.recognize_number(image_path, threshold)
            if result:
                logger.info(f"Success with threshold {threshold}: {result}")
                return result

        logger.warning("No digits found with any threshold")
        return ""


def main():
    """Main function to run the number recognition."""
    logger.info("Starting number recognition application")
    # Initialize recognizer
    recognizer = NumberRecognizer()

    if not recognizer.digit_templates:
        logger.error("No digit templates loaded!")
        return

    # Process the example image
    example_image_path = os.path.join(recognizer.example_image_path, "example.png")

    try:
        # Try with multiple thresholds
        result = recognizer.recognize_with_multiple_thresholds(example_image_path)

        if result:
            logger.info("=== FINAL RESULT ===")
            logger.info(f"Recognized number: {result}")
        else:
            logger.error("Failed to recognize any number")

    except Exception as e:
        logger.error(f"Error: {e}")


if __name__ == "__main__":
    main()
