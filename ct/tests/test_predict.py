import numpy as np
import os
import sys
import json

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Import the modules
from ct_system import preprocessing, unet
from ct_system.image_classifier import VGGClassifier
from ct_system.metadata_fusion import advanced_metadata_fusion
from ct_system.uncertainty import estimate_uncertainty
from ct_system.gradcam import explain, heatmap_to_base64

# Create a dummy image file for testing
def create_dummy_image():
    # Create a simple dummy image
    img = np.random.rand(224, 224, 3) * 255
    img = img.astype(np.uint8)
    
    # Save as a PNG file
    from PIL import Image
    pil_img = Image.fromarray(img)
    pil_img.save("dummy_ct_scan.png")
    return "dummy_ct_scan.png"

def test_full_pipeline():
    try:
        print("Testing full pipeline...")
        
        # Create dummy image
        img_path = create_dummy_image()
        print(f"Created dummy image: {img_path}")
        
        # Instantiate shared objects
        SEG = unet.UNetSegmenter()
        VGG = VGGClassifier()
        
        print("Models loaded:")
        print(f"  UNet model: {SEG.model is not None}")
        print(f"  VGG model: {VGG.model is not None}")
        
        # Preprocessing
        print("Running preprocessing...")
        img = preprocessing.advanced_preprocess(img_path, target_size=(224, 224))
        print(f"Preprocessed image shape: {img.shape}")
        
        # Segmentation
        print("Running segmentation...")
        mask = SEG.predict(img)
        print(f"Segmentation mask shape: {mask.shape}")
        
        # Extract features
        print("Extracting features...")
        image_features = {
            "mean_intensity": float(np.mean(img)), 
            "mask_mean": float(np.mean(mask)),
            "mask_std": float(np.std(mask)),
            "intensity_std": float(np.std(img)),
            "mask_area": float(np.sum(mask > 0.5)),
            "intensity_max": float(np.max(img)),
            "intensity_min": float(np.min(img))
        }
        print(f"Extracted features: {image_features}")
        
        # Metadata fusion
        print("Running metadata fusion...")
        metadata = {"age": 65, "hypertension": 1}
        features = advanced_metadata_fusion(image_features, metadata)
        print(f"Fused features count: {len(list(features.keys()))}")
        
        # VGG classifier prediction
        print("Running VGG classifier prediction...")
        cls = VGG.predict_image(img)
        print(f"VGG prediction: {cls}")
        
        # Uncertainty estimation
        print("Running uncertainty estimation...")
        unc = estimate_uncertainty(lambda inp, **k: cls, None, method="bootstrap")
        print(f"Uncertainty: {unc}")
        
        # Grad-CAM visualization
        print("Running Grad-CAM...")
        hm = explain(preprocess_image=img)
        print(f"Grad-CAM shape: {hm.shape}")
        
        # Create visualizations
        print("Creating visualizations...")
        from webapp.app import _create_segmentation_visualization, _create_feature_visualization, _create_model_comparison_visualization
        
        seg_vis = _create_segmentation_visualization(img, mask)
        print(f"Segmentation visualization created, length: {len(seg_vis) if seg_vis else 0}")
        
        feat_vis = _create_feature_visualization(img, mask, image_features)
        print(f"Feature visualization created, length: {len(feat_vis) if feat_vis else 0}")
        
        # Create mock predictions for comparison visualization
        mock_predictions = {
            "vgg_classifier": cls
        }
        comp_vis = _create_model_comparison_visualization(mock_predictions)
        print(f"Comparison visualization created, length: {len(comp_vis) if comp_vis else 0}")

        print("All tests passed!")
        return True
        
    except Exception as e:
        print(f"Error in pipeline: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_full_pipeline()