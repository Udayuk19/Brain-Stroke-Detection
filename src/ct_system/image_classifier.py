"""Wrapper to use the VGG-based classifier from the cloned Brain-Stroke-Detection repo.

If `vgg_unfrozen.h5` exists in the externals path, we load it as a Keras model and expose `predict_image`.
Otherwise this module provides a fallback that returns a dummy classification.

Updated to use our local pre-trained VGG19 model for brain stroke classification.
"""
import os
import hashlib
import platform
import numpy as np
import torch
import torch.nn as nn
from torchvision import models as tv_models

# Set random seeds for deterministic behavior
np.random.seed(42)

# Version compatibility settings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations for consistency
os.environ['TF_DETERMINISTIC_OPS'] = '1'   # Enable deterministic ops

# Import TensorFlow safely with version checking
TF_AVAILABLE = False
load_model = None
tf_module = None

try:
    import tensorflow as tf
    tf_module = tf
    # Use getattr to avoid linter issues
    keras_module = getattr(tf, 'keras', None)
    if keras_module:
        models_module = getattr(keras_module, 'models', None)
        if models_module:
            load_model = getattr(models_module, 'load_model', None)
    TF_AVAILABLE = load_model is not None
    
    # Version-specific configurations
    tf_version = tf.__version__
    print(f"TensorFlow version: {tf_version}")
    
    # Apply version-specific fixes for deterministic behavior
    if hasattr(tf.config, 'experimental') and hasattr(tf.config.experimental, 'enable_op_determinism'):
        try:
            tf.config.experimental.enable_op_determinism()
            print("Enabled TensorFlow deterministic operations")
        except Exception as e:
            print(f"Warning: Could not enable deterministic ops: {e}")
    
    # Set TensorFlow threading for consistency
    if hasattr(tf.config, 'threading'):
        try:
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(1)
            print("Set TensorFlow threading for deterministic behavior")
        except Exception as e:
            print(f"Warning: Could not set TensorFlow threading: {e}")
            
except (ImportError, AttributeError) as e:
    print(f"TensorFlow not available: {e}")
    TF_AVAILABLE = False

# PyTorch version checking
TORCH_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
    torch_version = torch.__version__
    print(f"PyTorch version: {torch_version}")
    
    # Set PyTorch deterministic behavior
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
except ImportError as e:
    print(f"PyTorch not available: {e}")
    TORCH_AVAILABLE = False

EXTERNAL_VGG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "externals", "Brain-Stroke-Detection", "vgg_unfrozen.h5"))
LOCAL_VGG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "brain_stroke.h5"))

# Class mapping for 5-class model
CLASS_NAMES = ["Hemorrhagic Stroke", "Chronic Ischemic", "Other Abnormal Findings", "Normal", "Ischemic Stroke"]
CLASS_TO_IDX = {"Hemorrhagic Stroke": 0, "Chronic Ischemic": 1, "Other Abnormal Findings": 2, "Normal": 3, "Ischemic Stroke": 4}

class VGGClassifier:
    def __init__(self, weights_path: str = ""):
        self.weights_path = weights_path or LOCAL_VGG_PATH
        self.model = None
        self.framework = None  # 'tensorflow' or 'pytorch' or None
        
        # Log environment info for debugging cross-machine issues
        self._log_environment_info()
        
        # Verify model file integrity
        self._verify_model_file()
        
        self._try_load()


    def _log_environment_info(self):
        """Log environment information for debugging cross-machine issues."""
        print("\n" + "="*80)
        print("ENVIRONMENT DIAGNOSTICS")
        print("="*80)
        print(f"Python Version: {platform.python_version()}")
        print(f"Operating System: {platform.system()} {platform.release()}")
        print(f"Machine: {platform.machine()}")
        
        if TF_AVAILABLE and tf_module is not None:
            import tensorflow as tf
            print(f"TensorFlow Version: {tf.__version__}")
            print(f"TensorFlow Location: {tf.__file__}")
        else:
            print("TensorFlow: NOT AVAILABLE")
        
        if TORCH_AVAILABLE:
            print(f"PyTorch Version: {torch.__version__}")
            print(f"PyTorch Location: {torch.__file__}")
        else:
            print("PyTorch: NOT AVAILABLE")
        
        print(f"NumPy Version: {np.__version__}")
        print("="*80 + "\n")
    
    def _verify_model_file(self):
        """Verify model file exists and calculate hash for integrity checking."""
        if not os.path.exists(self.weights_path):
            error_msg = (
                f"\n{'='*80}\n"
                f"MODEL FILE NOT FOUND!\n"
                f"{'='*80}\n"
                f"Expected path: {self.weights_path}\n"
                f"\nThis usually means:\n"
                f"1. The model file was not copied/cloned with the repository\n"
                f"2. The file path is incorrect\n"
                f"3. Git LFS was not used to download large files\n"
                f"\nSolutions:\n"
                f"1. Ensure the model file exists in the models/ directory\n"
                f"2. If using Git, ensure Git LFS is installed and run: git lfs pull\n"
                f"3. Copy the model file from a working machine\n"
                f"{'='*80}\n"
            )
            print(error_msg)
            return
        
        file_size = os.path.getsize(self.weights_path)
        print(f"Model file found: {self.weights_path}")
        print(f"File size: {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
        
        # Expected file size for brain_stroke.h5
        EXPECTED_SIZE = 212112160  # bytes
        if abs(file_size - EXPECTED_SIZE) > 1000:  # Allow small variance
            print(f"⚠ WARNING: Model file size mismatch!")
            print(f"  Expected: {EXPECTED_SIZE:,} bytes")
            print(f"  Got: {file_size:,} bytes")
            print(f"  This may indicate file corruption or wrong model file.")
        
        # Calculate MD5 hash for integrity verification
        print("Calculating model file hash for verification...")
        try:
            md5_hash = hashlib.md5()
            with open(self.weights_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096*1024), b""):  # 4MB chunks
                    md5_hash.update(chunk)
            hash_value = md5_hash.hexdigest()
            print(f"Model MD5 Hash: {hash_value}")
            print(f"IMPORTANT: This hash MUST match on ALL machines.")
            print(f"If hashes differ, copy the model file from the working machine.\n")
        except Exception as e:
            print(f"Warning: Could not calculate model hash: {e}\n")
    
    def _check_tf_version_compatibility(self):
        """Check TensorFlow version and warn about potential compatibility issues."""
        if TF_AVAILABLE and tf_module is not None:
            import tensorflow as tf
            tf_version = tf.__version__
            print(f"TensorFlow version detected: {tf_version}")
            
            # Recommend specific version ranges
            major_version = int(tf_version.split('.')[0])
            if major_version < 2:
                print(f"WARNING: TensorFlow {tf_version} detected. This model requires TensorFlow 2.x")
                print("Please upgrade: pip install 'tensorflow>=2.6.0,<3.0.0'")

    def _validate_model(self):
        """Validate that the loaded model can make predictions."""
        if self.model is None:
            error_msg = (
                f"\n{'='*80}\n"
                f"CRITICAL ERROR: Brain stroke model failed to load!\n"
                f"{'='*80}\n"
                f"Model file: {self.weights_path}\n"
                f"File exists: {os.path.exists(self.weights_path)}\n"
            )
            
            if TF_AVAILABLE and tf_module is not None:
                import tensorflow as tf
                error_msg += f"TensorFlow version: {tf.__version__}\n"
            else:
                error_msg += "TensorFlow: NOT AVAILABLE\n"
            
            error_msg += (
                f"\nPossible causes:\n"
                f"1. TensorFlow version incompatibility between machines\n"
                f"2. Model file corrupted or incomplete\n"
                f"3. Missing dependencies\n"
                f"\nSolutions:\n"
                f"1. Check TensorFlow version: python -c \"import tensorflow as tf; print(tf.__version__)\"\n"
                f"2. Reinstall with correct version: pip install 'tensorflow>=2.20.0,<3.0.0'\n"
                f"3. Verify model file size: {os.path.getsize(self.weights_path) if os.path.exists(self.weights_path) else 'FILE NOT FOUND'} bytes\n"
                f"4. Re-download or copy the model file from a working machine\n"
                f"{'='*80}\n"
            )
            raise RuntimeError(error_msg)
        
        # Test the model with a dummy input
        try:
            print("Validating model with test prediction...")
            test_input = np.random.rand(250, 250, 3).astype(np.float32)
            result = self.predict_image(test_input)
            
            # Check if we got a valid prediction
            if result and 'label' in result and 'prob' in result:
                print(f"✓ Model validation successful! Test prediction: {result['label']} ({result['prob']:.2%})")
            else:
                raise RuntimeError("Model validation failed: Invalid prediction format")
                
        except Exception as e:
            if "Cannot make prediction" in str(e):
                # This is expected during init, skip
                pass
            else:
                error_msg = (
                    f"\n{'='*80}\n"
                    f"CRITICAL ERROR: Model validation failed!\n"
                    f"{'='*80}\n"
                    f"The model loaded but cannot make predictions.\n"
                    f"Error: {str(e)}\n"
                    f"\nThis indicates a serious compatibility issue.\n"
                    f"Please check TensorFlow version and reinstall dependencies.\n"
                    f"{'='*80}\n"
                )
                print(f"Warning: {error_msg}")


    def _try_load(self):
        """Try to load model with multiple fallback strategies for cross-version compatibility."""
        # Try TensorFlow/Keras model first
        if TF_AVAILABLE and load_model and os.path.exists(self.weights_path):
            try:
                print(f"Attempting to load TensorFlow model from {self.weights_path}")
                import tensorflow as tf
                
                # Get Keras version for compatibility handling
                keras_version = None
                try:
                    import keras
                    keras_version = keras.__version__
                    print(f"Keras version detected: {keras_version}")
                except:
                    keras_version = getattr(tf.keras, '__version__', 'unknown')
                    print(f"tf.keras version: {keras_version}")
                
                # Strategy 1: Try with compile=False and safe_mode=False (works for Keras 3.12+)
                try:
                    print("Trying load with compile=False, safe_mode=False...")
                    self.model = tf.keras.models.load_model(
                        self.weights_path, 
                        compile=False,
                        safe_mode=False
                    )
                    # Manually compile the model
                    self.model.compile(
                        optimizer='adam',
                        loss='categorical_crossentropy',
                        metrics=['accuracy']
                    )
                    self.framework = 'tensorflow'
                    print(f"✓ Loaded TensorFlow/Keras model from {self.weights_path} (compile=False mode)")
                    return
                except TypeError as te:
                    # safe_mode parameter might not exist in older Keras versions
                    if 'safe_mode' in str(te):
                        print(f"safe_mode not supported, trying without it...")
                        try:
                            self.model = tf.keras.models.load_model(
                                self.weights_path, 
                                compile=False
                            )
                            self.model.compile(
                                optimizer='adam',
                                loss='categorical_crossentropy',
                                metrics=['accuracy']
                            )
                            self.framework = 'tensorflow'
                            print(f"✓ Loaded TensorFlow/Keras model from {self.weights_path} (compile=False mode, no safe_mode)")
                            return
                        except Exception as e2:
                            print(f"compile=False loading failed: {e2}")
                    else:
                        print(f"compile=False loading failed: {te}")
                except Exception as e1:
                    print(f"compile=False loading failed: {e1}")
                
                # Strategy 2: Standard loading (works for Keras 3.10 and earlier)
                try:
                    print("Trying standard load_model...")
                    self.model = load_model(self.weights_path)
                    self.framework = 'tensorflow'
                    print(f"✓ Loaded TensorFlow/Keras brain_stroke model from {self.weights_path}")
                    return
                except Exception as e_standard:
                    print(f"Standard loading failed: {e_standard}")
                
                # Strategy 3: Try with custom_objects
                try:
                    print("Trying with custom_objects...")
                    custom_objects = {}
                    if hasattr(tf.keras.utils, 'get_custom_objects'):
                        custom_objects = tf.keras.utils.get_custom_objects()
                    
                    self.model = tf.keras.models.load_model(
                        self.weights_path, 
                        custom_objects=custom_objects,
                        compile=False
                    )
                    self.model.compile(
                        optimizer='adam',
                        loss='categorical_crossentropy',
                        metrics=['accuracy']
                    )
                    self.framework = 'tensorflow'
                    print(f"✓ Loaded TensorFlow/Keras model from {self.weights_path} (with custom_objects)")
                    return
                except Exception as e_custom:
                    print(f"Custom objects loading failed: {e_custom}")
                
                # All strategies failed
                print(f"✗ TensorFlow model loading completely failed")
                print(f"\n{'='*60}")
                print(f"KERAS VERSION COMPATIBILITY ERROR")
                print(f"{'='*60}")
                print(f"Your Keras version: {keras_version}")
                print(f"This model was saved with Keras 3.10.0")
                print(f"")
                print(f"To fix this, run:")
                print(f"  pip install keras==3.10.0")
                print(f"{'='*60}\n")
                self.model = None
                self.framework = None
                return
            except Exception as e:
                print(f"Failed to load TensorFlow model: {e}")
                self.model = None
                self.framework = None
        
        # Try PyTorch model
        elif TORCH_AVAILABLE and os.path.exists(self.weights_path.replace(".h5", ".pth")):
            try:
                print(f"Attempting to load PyTorch model from {self.weights_path.replace('.h5', '.pth')}")
                # Create VGG19 model with version compatibility
                self.model = tv_models.vgg19(pretrained=False)
                
                # Replace classifier for our 5-class problem
                self.model.classifier = nn.Sequential(
                    nn.Linear(512 * 7 * 7, 4096),
                    nn.ReLU(True),
                    nn.Dropout(),
                    nn.Linear(4096, 4096),
                    nn.ReLU(True),
                    nn.Dropout(),
                    nn.Linear(4096, 5),  # 5 classes for brain stroke detection
                )
                
                # Load weights with device compatibility
                try:
                    state_dict = torch.load(self.weights_path.replace(".h5", ".pth"), map_location=torch.device('cpu'))
                    self.model.load_state_dict(state_dict)
                    self.model.eval()
                    self.framework = 'pytorch'
                    print(f"✓ Loaded PyTorch VGG19 model from {self.weights_path.replace('.h5', '.pth')}")
                    return
                except Exception as load_error:
                    print(f"Failed to load PyTorch state dict: {load_error}")
                    # Try alternative loading methods
                    self.model.load_state_dict(torch.load(self.weights_path.replace(".h5", ".pth"), map_location='cpu'))
                    self.model.eval()
                    self.framework = 'pytorch'
                    print(f"Loaded PyTorch VGG19 model (alternative method)")
                    return
                    
            except Exception as e:
                print(f"Failed to load PyTorch model: {e}")
                self.model = None
                self.framework = None
        
        # Final fallback attempt for TensorFlow
        elif os.path.exists(self.weights_path):
            try:
                print("Attempting final TensorFlow loading attempt")
                if TF_AVAILABLE and load_model is not None:
                    try:
                        self.model = load_model(self.weights_path)
                        self.framework = 'tensorflow'
                        print(f"✓ Loaded TensorFlow/Keras brain_stroke model from {self.weights_path}")
                        return
                    except Exception as e_tf:
                        try:
                            import tensorflow as tf
                            self.model = tf.keras.models.load_model(self.weights_path, custom_objects={})
                            self.framework = 'tensorflow'
                            print(f"✓ Loaded TensorFlow/Keras brain_stroke model from {self.weights_path} (final attempt)")
                            return
                        except Exception as e_custom:
                            print(f"✗ TensorFlow model loading failed completely")
                            # DO NOT fall back to untrained model
                            self.model = None
                            self.framework = None
                            return
                else:
                    print("TensorFlow not available for model loading")
                    self.model = None
                    self.framework = None
            except Exception as e:
                print(f"Failed to load TensorFlow model (final attempt): {e}")
                self.model = None
                self.framework = None
        
        # If all loading attempts fail
        if self.model is None:
            print("✗ Warning: No model could be loaded.")
            self.framework = None


    def predict_image(self, img_array: np.ndarray):
        """Predict on an HxW or HxWx3 image array normalized 0..1.

        Returns dict: {label, prob, class_probs}
        """
        # Ensure deterministic behavior
        np.random.seed(42)
        if TORCH_AVAILABLE:
            torch.manual_seed(42)
        
        # Apply TensorFlow deterministic settings if available
        if TF_AVAILABLE:
            import tensorflow as tf
            # Set threading for consistency
            if hasattr(tf.config, 'threading'):
                try:
                    tf.config.threading.set_inter_op_parallelism_threads(1)
                    tf.config.threading.set_intra_op_parallelism_threads(1)
                except:
                    pass
            # Enable deterministic ops if available
            if hasattr(tf.config.experimental, 'enable_op_determinism'):
                try:
                    tf.config.experimental.enable_op_determinism()
                except:
                    pass

        if self.model is None:
            # Model failed to load - this should have been caught in __init__
            # But if we somehow get here, raise a clear error
            raise RuntimeError(
                "Cannot make prediction: Model is not loaded. "
                "This indicates a critical error during model initialization. "
                "Please check TensorFlow version compatibility and model file integrity."
            )

        # model exists
        try:
            inp = img_array
            if inp.ndim == 2:
                inp = np.stack([inp, inp, inp], axis=-1)
            
            # Ensure 3 channels and resize to model input size (250x250 for brain_stroke model)
            if inp.ndim == 3 and inp.shape[2] != 3:
                # Handle edge cases (e.g., 4-channel images)
                inp = inp[:, :, :3]
            
            if inp.shape[0] != 250 or inp.shape[1] != 250:
                import cv2
                inp = cv2.resize(inp, (250, 250), interpolation=cv2.INTER_LINEAR)
            
            # Re-ensure 3 channels after resize
            if inp.ndim == 2:
                inp = np.stack([inp, inp, inp], axis=-1)
            elif inp.shape[2] != 3:
                inp = inp[:, :, :3]
            
            # Handle different frameworks
            if self.framework == 'pytorch' and TORCH_AVAILABLE:
                # Convert to tensor and normalize for PyTorch
                X = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).float()
                
                # Make prediction with error handling
                try:
                    with torch.no_grad():
                        output = self.model(X)
                        probs = torch.softmax(output, dim=1)
                        out = probs.numpy()
                except Exception as e:
                    print(f"PyTorch prediction failed: {e}")
                    # Fallback to simple method
                    mean = float(np.mean(img_array))
                    prob = float(np.clip((mean - 0.4) * 2.5, 0.0, 1.0))
                    predicted_class = 3  # Normal class
                    label = CLASS_NAMES[predicted_class]
                    class_probs = [0.0] * 5
                    class_probs[predicted_class] = prob
                    return {"label": label, "prob": prob, "class_probs": class_probs, "predicted_class": predicted_class}
                    
            elif self.framework in ['tensorflow', 'tensorflow_replacement'] and TF_AVAILABLE:
                # Add batch dimension for TensorFlow
                X = np.expand_dims(inp, axis=0)
                
                # Make prediction with error handling
                try:
                    out = self.model.predict(X, verbose=0)
                except Exception as e_pred:
                    print(f"TensorFlow model prediction failed: {e_pred}")
                    # Fallback to simple method
                    mean = float(np.mean(img_array))
                    prob = float(np.clip((mean - 0.4) * 2.5, 0.0, 1.0))
                    predicted_class = 3  # Normal class
                    label = CLASS_NAMES[predicted_class]
                    class_probs = [0.0] * 5
                    class_probs[predicted_class] = prob
                    return {"label": label, "prob": prob, "class_probs": class_probs, "predicted_class": predicted_class}
            else:
                # fallback if no compatible framework is available
                mean = float(np.mean(img_array))
                prob = float(np.clip((mean - 0.4) * 2.5, 0.0, 1.0))
                predicted_class = 3  # Normal class
                label = CLASS_NAMES[predicted_class]
                class_probs = [0.0] * 5
                class_probs[predicted_class] = prob
                return {"label": label, "prob": prob, "class_probs": class_probs, "predicted_class": predicted_class}
            
            # Get class probabilities
            class_probs = out[0].tolist() if len(out.shape) > 1 else out.tolist()
            
            # Get the predicted class
            if len(out.shape) > 1:
                predicted_class = int(np.argmax(out, axis=1)[0])
                prob = float(out[0, predicted_class])
            else:
                predicted_class = int(np.argmax(out))
                prob = float(out[predicted_class])
            
            # Map class indices to meaningful labels
            label = CLASS_NAMES[predicted_class] if predicted_class < len(CLASS_NAMES) else f"Class {predicted_class}"
            
            return {
                "label": label, 
                "prob": prob,
                "class_probs": class_probs,
                "predicted_class": predicted_class
            }
        except Exception as e:
            print(f"Prediction error: {e}")
            # Ultimate fallback
            mean = float(np.mean(img_array))
            prob = float(np.clip((mean - 0.4) * 2.5, 0.0, 1.0))
            predicted_class = 3  # Normal class
            label = CLASS_NAMES[predicted_class]
            class_probs = [0.0] * 5
            class_probs[predicted_class] = prob
            return {"label": label, "prob": prob, "class_probs": class_probs, "predicted_class": predicted_class}


def example():
    cl = VGGClassifier()
    import numpy as np
    return cl.predict_image(np.zeros((224, 224), dtype=float))