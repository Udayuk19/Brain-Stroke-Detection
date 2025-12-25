"""Utilities for fusing image features with clinical metadata.

This module defines a `fuse_metadata` function that merges extracted image features
and patient metadata into a single feature dict suitable for machine learning models.
It implements advanced metadata fusion techniques for better model performance.
"""

from typing import Dict, Any
import numpy as np


def fuse_metadata(image_features: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Combine two dicts into a flattened feature dict with advanced preprocessing.

    Rules:
    - Prefix image features with 'img_' and metadata with 'meta_'.
    - Convert booleans to ints, and handle missing keys gracefully.
    - Apply normalization and encoding techniques for better model performance.
    """
    out = {}
    
    # Process image features
    for k, v in (image_features or {}).items():
        out[f"img_{k}"] = _to_number(v)
    
    # Process metadata with advanced encoding
    for k, v in (metadata or {}).items():
        processed_value = _process_metadata_feature(k, v)
        out[f"meta_{k}"] = processed_value
    
    return out


def _to_number(x: Any):
    """Convert a value to a number."""
    if x is None:
        return 0.0
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    try:
        return float(x)
    except Exception:
        return 0.0


def _process_metadata_feature(key: str, value: Any) -> float:
    """Process a metadata feature with appropriate encoding."""
    # Convert to number first
    num_value = _to_number(value)
    
    # Apply specific transformations based on feature type
    if key.lower() in ['age', 'age_years']:
        # Age: Apply min-max scaling (assuming 0-120 range)
        return max(0.0, min(1.0, num_value / 120.0))
    elif key.lower() in ['hypertension', 'diabetes', 'smoking', 'gender']:
        # Binary features: Ensure 0.0 or 1.0
        return 1.0 if num_value > 0.5 else 0.0
    else:
        # Other numerical features: Keep as-is
        return num_value


def advanced_metadata_fusion(image_features: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Advanced metadata fusion with interaction terms and feature engineering.
    
    This function creates a rich feature set by combining image features with
    clinical metadata, including interaction terms and polynomial features.
    """
    # Basic fusion
    basic_features = fuse_metadata(image_features, metadata)
    
    # Add interaction features
    enhanced_features = basic_features.copy()
    
    # Create interaction terms between important features
    meta_features = {k: v for k, v in basic_features.items() if k.startswith("meta_")}
    img_features = {k: v for k, v in basic_features.items() if k.startswith("img_")}
    
    # Add some interaction terms
    for meta_key, meta_val in meta_features.items():
        for img_key, img_val in img_features.items():
            # Create interaction term
            interaction_key = f"inter_{meta_key.replace('meta_', '')}_{img_key.replace('img_', '')}"
            enhanced_features[interaction_key] = float(meta_val) * float(img_val)
    
    # Add polynomial features for important metadata
    for key, value in meta_features.items():
        # Add squared term
        squared_key = f"{key}_squared"
        enhanced_features[squared_key] = float(value) ** 2
        
        # Add cubic term
        cubic_key = f"{key}_cubic"
        enhanced_features[cubic_key] = float(value) ** 3
    
    return enhanced_features


class MetadataFusionEngine:
    """Advanced metadata fusion engine with configurable preprocessing."""
    
    def __init__(self):
        self.normalization_params = {}
    
    def fit_normalization(self, metadata_list: list):
        """Fit normalization parameters from a list of metadata dictionaries."""
        if not metadata_list:
            return
            
        # Collect all metadata keys
        all_keys = set()
        for metadata in metadata_list:
            all_keys.update(metadata.keys())
        
        # Calculate min/max for each key
        for key in all_keys:
            values = []
            for metadata in metadata_list:
                if key in metadata:
                    try:
                        values.append(float(metadata[key]))
                    except (ValueError, TypeError):
                        pass
            
            if values:
                self.normalization_params[key] = {
                    'min': min(values),
                    'max': max(values),
                    'range': max(values) - min(values) or 1.0  # Avoid division by zero
                }
    
    def normalize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize metadata using fitted parameters."""
        normalized = {}
        for key, value in metadata.items():
            try:
                float_val = float(value)
                if key in self.normalization_params:
                    params = self.normalization_params[key]
                    normalized[key] = (float_val - params['min']) / params['range']
                else:
                    normalized[key] = float_val
            except (ValueError, TypeError):
                normalized[key] = 0.0
        return normalized


# Example usage
if __name__ == "__main__":
    # Example image features
    image_features = {
        "mean_intensity": 0.65,
        "std_intensity": 0.12,
        "texture_score": 0.78,
        "edge_density": 0.45
    }
    
    # Example metadata
    metadata = {
        "age": 65,
        "hypertension": 1,
        "diabetes": 0,
        "gender": "M"
    }
    
    # Basic fusion
    basic_result = fuse_metadata(image_features, metadata)
    print("Basic fusion result:")
    for k, v in basic_result.items():
        print(f"  {k}: {v}")
    
    # Advanced fusion
    advanced_result = advanced_metadata_fusion(image_features, metadata)
    print("\nAdvanced fusion result:")
    for k, v in advanced_result.items():
        print(f"  {k}: {v}")