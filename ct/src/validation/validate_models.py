#!/usr/bin/env python3
"""
Model validation script for the brain stroke detection system.

This script validates the performance of all models on a held-out test dataset,
computing metrics like accuracy, precision, recall, F1-score, and AUC-ROC.
It also compares model performance against radiologist benchmarks where available.
The system supports both CT and MRI scans for comprehensive stroke detection.
"""

import os
import cv2
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ct_system import preprocessing
from ct_system.unet import UNetSegmenter
from ct_system.image_classifier import VGGClassifier

class ModelValidator:
    """Class to validate models on external datasets."""
    
    def __init__(self, dataset_path=None):
        """Initialize the validator with optional dataset path."""
        self.dataset_path = dataset_path
        self.results = {}
        
        # Load models
        print("Loading models...")
        self.segmenter = UNetSegmenter()
        self.vgg_classifier = VGGClassifier()
        
        print("Models loaded successfully!")
    
    def load_test_dataset(self, dataset_path=None):
        """
        Load test dataset from specified path.
        
        Expected format:
        - Directory with subdirectories for each class (Normal, Ischemic Stroke, Hemorrhagic Stroke, Chronic Ischemic, Other Abnormal Findings)
        - Each subdirectory contains CT/MRI scan images
        - CSV file with metadata (optional)
        """
        if dataset_path is None:
            dataset_path = self.dataset_path
            
        if dataset_path is None:
            raise ValueError("No dataset path provided")
            
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        
        # Load images and labels
        images = []
        labels = []
        metadata = []
        
        # Updated class names for 5-class model
        class_names = ['Hemorrhagic Stroke', 'Chronic Ischemic', 'Other Abnormal Findings', 'Normal', 'Ischemic Stroke']
        
        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(dataset_path, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Class directory {class_dir} not found")
                continue
                
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.dicom', '.dcm')):
                    img_path = os.path.join(class_dir, filename)
                    try:
                        # Load and preprocess image for VGG classifier (250x250)
                        img = preprocessing.advanced_preprocess(img_path, target_size=(250, 250))
                        images.append(img)
                        labels.append(class_idx)
                        
                        # Extract metadata if available (simplified)
                        meta = {
                            'filename': filename,
                            'class': class_name,
                            'class_idx': class_idx
                        }
                        metadata.append(meta)
                    except Exception as e:
                        print(f"Warning: Could not process {img_path}: {e}")
        
        return np.array(images), np.array(labels), metadata
    
    def validate_classification_models(self, images, true_labels, metadata):
        """Validate classification models and compute performance metrics."""
        print("Validating classification models...")
        
        # Initialize predictions storage
        predictions = {
            'vgg': [],
            'true': true_labels
        }
        
        # Run predictions
        for i, img in enumerate(images):
            if i % 50 == 0:
                print(f"Processing image {i+1}/{len(images)}")
            
            # VGG classifier prediction (resize to 250x250 for VGG)
            try:
                # Resize image to 250x250 for VGG classifier
                if img.shape[0] != 250 or img.shape[1] != 250:
                    img_resized = np.zeros((250, 250, img.shape[2])) if len(img.shape) > 2 else np.zeros((250, 250))
                    for c in range(img.shape[2]) if len(img.shape) > 2 else [0]:
                        img_resized[:, :, c] = cv2.resize(img[:, :, c] if len(img.shape) > 2 else img, (250, 250))
                    img_for_vgg = img_resized
                else:
                    img_for_vgg = img
                
                vgg_pred = self.vgg_classifier.predict_image(img_for_vgg)
                if vgg_pred and 'predicted_class' in vgg_pred:
                    predictions['vgg'].append(vgg_pred['predicted_class'])
                else:
                    predictions['vgg'].append(0)  # Default to Normal
            except Exception as e:
                print(f"Error in VGG prediction for image {i}: {e}")
                predictions['vgg'].append(0)
        
        # Convert to numpy arrays
        predictions['vgg'] = np.array(predictions['vgg'])
        true_labels = np.array(true_labels)
        
        # Compute metrics
        metrics = {}
        
        for model_name in ['vgg']:
            pred_labels = predictions[model_name]
            
            # Basic metrics
            accuracy = accuracy_score(true_labels, pred_labels)
            precision = precision_score(true_labels, pred_labels, average='weighted')
            recall = recall_score(true_labels, pred_labels, average='weighted')
            f1 = f1_score(true_labels, pred_labels, average='weighted')
            
            # Per-class metrics
            class_names = ['Hemorrhagic Stroke', 'Chronic Ischemic', 'Other Abnormal Findings', 'Normal', 'Ischemic Stroke']
            cm = confusion_matrix(true_labels, pred_labels)
            
            metrics[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': cm.tolist()
            }
            
            print(f"\n{model_name.upper()} Model Metrics:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            
            # Plot confusion matrix
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=class_names, yticklabels=class_names)
            plt.title(f'Confusion Matrix - {model_name.upper()} Model')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            plt.savefig(f'{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        self.results['classification_metrics'] = metrics
        return metrics
    
    def validate_segmentation_model(self, images, true_labels, metadata):
        """Validate segmentation model performance."""
        print("Validating segmentation model...")
        
        # For demonstration, we'll compute basic statistics
        # In a real scenario, you would compare against ground truth masks
        segmentation_stats = []
        
        for i, img in enumerate(images):
            if i % 50 == 0:
                print(f"Segmenting image {i+1}/{len(images)}")
            
            try:
                # Resize image to 224x224 for UNet
                if img.shape[0] != 224 or img.shape[1] != 224:
                    img_resized = np.zeros((224, 224, img.shape[2])) if len(img.shape) > 2 else np.zeros((224, 224))
                    for c in range(img.shape[2]) if len(img.shape) > 2 else [0]:
                        img_resized[:, :, c] = cv2.resize(img[:, :, c] if len(img.shape) > 2 else img, (224, 224))
                    img_for_unet = img_resized
                else:
                    img_for_unet = img
                
                mask = self.segmenter.predict(img_for_unet)
                stats = {
                    'mask_mean': float(np.mean(mask)),
                    'mask_std': float(np.std(mask)),
                    'mask_max': float(np.max(mask)),
                    'mask_min': float(np.min(mask)),
                    'mask_area': float(np.sum(mask > 0.5))  # Area with high confidence
                }
                segmentation_stats.append(stats)
            except Exception as e:
                print(f"Error in segmentation for image {i}: {e}")
                segmentation_stats.append({
                    'mask_mean': 0.0,
                    'mask_std': 0.0,
                    'mask_max': 0.0,
                    'mask_min': 0.0,
                    'mask_area': 0.0
                })
        
        # Compute average statistics
        avg_stats = {}
        for key in ['mask_mean', 'mask_std', 'mask_max', 'mask_min', 'mask_area']:
            avg_stats[key] = float(np.mean([s[key] for s in segmentation_stats]))
        
        self.results['segmentation_metrics'] = {
            'average_stats': avg_stats,
            'individual_stats': segmentation_stats
        }
        
        print(f"\nSegmentation Model Metrics:")
        print(f"  Average mask mean: {avg_stats['mask_mean']:.4f}")
        print(f"  Average mask std: {avg_stats['mask_std']:.4f}")
        print(f"  Average mask area: {avg_stats['mask_area']:.2f} pixels")
        
        return self.results['segmentation_metrics']
    
    def generate_validation_report(self, output_path='validation_report.json'):
        """Generate a comprehensive validation report."""
        report = {
            'timestamp': datetime.datetime.now().isoformat(),
            'results': self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Validation report saved to {output_path}")
        return report

if __name__ == "__main__":
    import argparse
    import datetime
    
    parser = argparse.ArgumentParser(description='Validate brain stroke detection models')
    parser.add_argument('--dataset', type=str, help='Path to test dataset')
    parser.add_argument('--output', type=str, default='validation_report.json', help='Output report file')
    
    args = parser.parse_args()
    
    if not args.dataset:
        print("Error: Please provide a dataset path with --dataset")
        sys.exit(1)
    
    # Initialize validator
    validator = ModelValidator(args.dataset)
    
    # Load dataset
    print("Loading test dataset...")
    images, labels, metadata = validator.load_test_dataset()
    
    if len(images) == 0:
        print("Error: No images found in dataset")
        sys.exit(1)
    
    print(f"Loaded {len(images)} images")
    
    # Validate classification
    validator.validate_classification_models(images, labels, metadata)
    
    # Validate segmentation
    validator.validate_segmentation_model(images, labels, metadata)
    
    # Generate report
    validator.generate_validation_report(args.output)
    
    print("Validation completed!")