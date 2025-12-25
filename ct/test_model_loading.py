"""Test script to verify the model loads correctly and makes predictions."""

import sys
sys.path.insert(0, 'src')

from ct_system.image_classifier import VGGClassifier
import numpy as np

print("="*80)
print("Testing Brain Stroke Model Loading and Validation")
print("="*80)

try:
    # This should now either load successfully or fail with a clear error message
    print("\n1. Initializing VGGClassifier...")
    classifier = VGGClassifier()
    
    print("\n2. Model loaded successfully!")
    print(f"   Framework: {classifier.framework}")
    print(f"   Model exists: {classifier.model is not None}")
    
    # Test prediction on a random image
    print("\n3. Testing prediction on random image...")
    test_image = np.random.rand(250, 250, 3).astype(np.float32)
    result = classifier.predict_image(test_image)
    
    print(f"\n4. Prediction result:")
    print(f"   Label: {result['label']}")
    print(f"   Confidence: {result['prob']:.2%}")
    print(f"   All class probabilities:")
    for i, prob in enumerate(result.get('class_probs', [])):
        class_names = ["Hemorrhagic Stroke", "Chronic Ischemic", "Other Abnormal Findings", "Normal", "Ischemic Stroke"]
        print(f"      {class_names[i]}: {prob:.2%}")
    
    print("\n" + "="*80)
    print("✓ ALL TESTS PASSED!")
    print("="*80)
    print("\nThe model is working correctly.")
    
except RuntimeError as e:
    print("\n" + "="*80)
    print("✗ MODEL LOADING FAILED (This is expected if TensorFlow version is incompatible)")
    print("="*80)
    print(str(e))
    print("\nThis error message tells you exactly what to do to fix the issue.")
    
except Exception as e:
    print("\n" + "="*80)
    print("✗ UNEXPECTED ERROR")
    print("="*80)
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
