"""Comprehensive environment verification script for brain stroke detection system.

Run this script on BOTH the working and non-working laptops, then compare outputs.
This will help identify exactly what's different between the two environments.

Usage:
    python verify_environment.py > environment_report.txt
"""

import sys
import os
import hashlib
import platform

print("=" * 80)
print("BRAIN STROKE DETECTION SYSTEM - ENVIRONMENT VERIFICATION")
print("=" * 80)
print()

# Section 1: System Information
print("[1] SYSTEM INFORMATION")
print("-" * 80)
print(f"Python Version: {sys.version}")
print(f"Python Executable: {sys.executable}")
print(f"Operating System: {platform.system()} {platform.release()}")
print(f"Machine: {platform.machine()}")
print(f"Processor: {platform.processor()}")
print()

# Section 2: Package Versions
print("[2] PACKAGE VERSIONS")
print("-" * 80)

critical_packages = [
    'numpy',
    'tensorflow',
    'torch',
    'torchvision',
    'opencv-python',
    'Pillow',
    'scipy',
    'Flask',
    'matplotlib',
    'scikit-learn',
    'keras'  # Check both standalone and tf.keras
]

for package_name in critical_packages:
    try:
        if package_name == 'opencv-python':
            import cv2
            version = cv2.__version__
            print(f"✓ {package_name:20s} : {version}")
        elif package_name == 'Pillow':
            import PIL
            version = PIL.__version__
            print(f"✓ {package_name:20s} : {version}")
        elif package_name == 'keras':
            try:
                import keras
                version = keras.__version__
                print(f"✓ {package_name:20s} : {version} (standalone)")
            except ImportError:
                try:
                    import tensorflow as tf
                    if hasattr(tf, 'keras'):
                        version = tf.keras.__version__ if hasattr(tf.keras, '__version__') else tf.__version__
                        print(f"✓ {package_name:20s} : {version} (via tf.keras)")
                    else:
                        print(f"✗ {package_name:20s} : NOT AVAILABLE")
                except ImportError:
                    print(f"✗ {package_name:20s} : NOT AVAILABLE")
        else:
            module = __import__(package_name.replace('-', '_'))
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {package_name:20s} : {version}")
    except ImportError as e:
        print(f"✗ {package_name:20s} : NOT INSTALLED ({e})")
    except Exception as e:
        print(f"✗ {package_name:20s} : ERROR ({e})")

print()

# Section 3: TensorFlow Detailed Info
print("[3] TENSORFLOW DETAILED INFORMATION")
print("-" * 80)
try:
    import tensorflow as tf
    print(f"TensorFlow Version: {tf.__version__}")
    print(f"Keras Version: {tf.keras.__version__ if hasattr(tf.keras, '__version__') else 'N/A'}")
    print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
    print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
    
    # Check for specific attributes/functions that might differ
    print(f"Has experimental.enable_op_determinism: {hasattr(tf.config, 'experimental') and hasattr(tf.config.experimental, 'enable_op_determinism')}")
    print(f"Has config.threading: {hasattr(tf.config, 'threading')}")
    
    # Try to get Keras load_model function
    try:
        from tensorflow.keras.models import load_model
        print(f"Can import tf.keras.models.load_model: YES")
    except ImportError as e:
        print(f"Can import tf.keras.models.load_model: NO ({e})")
        
except ImportError as e:
    print(f"TensorFlow not available: {e}")
except Exception as e:
    print(f"Error checking TensorFlow: {e}")

print()

# Section 4: PyTorch Info
print("[4] PYTORCH DETAILED INFORMATION")
print("-" * 80)
try:
    import torch
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
except ImportError:
    print("PyTorch not available")
except Exception as e:
    print(f"Error checking PyTorch: {e}")

print()

# Section 5: Model File Verification
print("[5] MODEL FILE VERIFICATION")
print("-" * 80)

model_path = os.path.join(os.path.dirname(__file__), 'models', 'brain_stroke.h5')
print(f"Model Path: {model_path}")
print(f"File Exists: {os.path.exists(model_path)}")

if os.path.exists(model_path):
    file_size = os.path.getsize(model_path)
    print(f"File Size: {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
    
    # Calculate MD5 hash for integrity verification
    print("Calculating MD5 hash (this may take a moment)...")
    try:
        md5_hash = hashlib.md5()
        with open(model_path, 'rb') as f:
            # Read in chunks to handle large files
            for chunk in iter(lambda: f.read(4096), b""):
                md5_hash.update(chunk)
        print(f"MD5 Hash: {md5_hash.hexdigest()}")
        print()
        print("IMPORTANT: The MD5 hash MUST be identical on all machines!")
        print("If hashes differ, the model file is corrupted or different.")
    except Exception as e:
        print(f"Error calculating hash: {e}")
else:
    print("✗ MODEL FILE NOT FOUND!")
    print("This is a critical error. The model file must be present.")

print()

# Section 6: Environment Variables
print("[6] ENVIRONMENT VARIABLES")
print("-" * 80)
env_vars = [
    'TF_ENABLE_ONEDNN_OPTS',
    'TF_DETERMINISTIC_OPS',
    'CUDA_VISIBLE_DEVICES',
    'TF_CPP_MIN_LOG_LEVEL'
]

for var in env_vars:
    value = os.environ.get(var, 'NOT SET')
    print(f"{var:30s} : {value}")

print()

# Section 7: Model Loading Test
print("[7] MODEL LOADING TEST")
print("-" * 80)

try:
    sys.path.insert(0, 'src')
    from ct_system.image_classifier import VGGClassifier
    
    print("Attempting to load model...")
    classifier = VGGClassifier()
    
    print(f"✓ Model loaded successfully!")
    print(f"  Framework: {classifier.framework}")
    print(f"  Model exists: {classifier.model is not None}")
    
    if classifier.model is not None:
        print()
        print("[8] TEST PREDICTION")
        print("-" * 80)
        
        import numpy as np
        test_image = np.random.rand(250, 250, 3).astype(np.float32)
        result = classifier.predict_image(test_image)
        
        print(f"✓ Prediction successful!")
        print(f"  Predicted Label: {result['label']}")
        print(f"  Confidence: {result['prob']:.4f} ({result['prob']*100:.2f}%)")
        print(f"  Class Probabilities:")
        class_names = ["Hemorrhagic Stroke", "Chronic Ischemic", "Other Abnormal Findings", "Normal", "Ischemic Stroke"]
        for i, prob in enumerate(result.get('class_probs', [])):
            print(f"    {class_names[i]:30s} : {prob:.4f} ({prob*100:.2f}%)")
    else:
        print("✗ Model is None - loading failed")
        
except Exception as e:
    print(f"✗ Model loading/prediction FAILED!")
    print(f"Error: {str(e)}")
    import traceback
    print("\nFull traceback:")
    traceback.print_exc()

print()
print("=" * 80)
print("VERIFICATION COMPLETE")
print("=" * 80)
print()
print("NEXT STEPS:")
print("1. Save this output to a file: python verify_environment.py > laptop1_report.txt")
print("2. Run the same command on the other laptop: python verify_environment.py > laptop2_report.txt")
print("3. Compare the two files to identify differences")
print("4. Pay special attention to:")
print("   - Package versions (especially TensorFlow, NumPy)")
print("   - Model file MD5 hash (MUST be identical)")
print("   - Model loading test results")
print("=" * 80)
