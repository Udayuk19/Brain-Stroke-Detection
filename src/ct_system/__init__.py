"""ct_system package - integration scaffold modules.

Keep implementations small and replaceable. Each module contains a small docstring explaining how to swap in real models.
"""
__all__ = [
    "preprocessing",
    "unet",
    "image_classifier",
    "gradcam",
    "metadata_fusion",
    "uncertainty",
]