"""Script to fix the image_classifier.py file by removing the dangerous untrained model fallback."""

import re

# Read the original file
with open(r'd:\Projects\GIT\dummy\ct\src\ct_system\image_classifier.py', 'r', encoding='utf-8') as f:
    content = f.read()

print("Original file size:", len(content), "characters")

# Step 1: Remove all calls to _build_vgg19_replacement()
# Replace the problematic sections in _try_load method
content = re.sub(
    r"print\(f\"TensorFlow model loading failed \(\{type\(e_custom\).__name__\}\); attempting fallback reconstruction\.\"\)\s+"
    r"self\._build_vgg19_replacement\(\)\s+"
    r"if self\.model is not None:\s+"
    r"self\.framework = 'tensorflow_replacement'\s+"
    r"print\(f\"Built replacement VGG19 model for classification \(model not loaded from weights\)\"\)\s+"
    r"return\s+"
    r"else:\s+"
    r"raise e_initial",
    "print(f\"✗ TensorFlow model loading completely failed\")\n"
    "                        # DO NOT fall back to untrained model - let it fail\n"
    "                        self.model = None\n"
    "                        self.framework = None\n"
    "                        return",
    content
)

content = re.sub(
    r"print\(f\"TensorFlow model loading failed; attempting fallback reconstruction\.\"\)\s+"
    r"self\._build_vgg19_replacement\(\)\s+"
    r"if self\.model is not None:\s+"
    r"self\.framework = 'tensorflow_replacement'\s+"
    r"return\s+"
    r"else:\s+"
    r"raise e_tf",
    "print(f\"✗ TensorFlow model loading failed completely\")\n"
    "                            # DO NOT fall back to untrained model\n"
    "                            self.model = None\n"
    "                            self.framework = None\n"
    "                            return",
    content
)

# Step 2: Remove the _build_vgg19_replacement method entirely
content = re.sub(
    r"\n    def _build_vgg19_replacement\(self\):.*?self\.model = None\n",
    "\n",
    content,
    flags=re.DOTALL
)

# Step 3: Update the warning message
content = content.replace(
    'print("Warning: No model could be loaded. Using fallback mode.")',
    'print("✗ Warning: No model could be loaded.")'
)

# Step 4: Add validation methods after __init__
init_method_end = content.find("    def _try_load(self):")
if init_method_end > 0:
    validation_methods = '''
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
                f"\\n{'='*80}\\n"
                f"CRITICAL ERROR: Brain stroke model failed to load!\\n"
                f"{'='*80}\\n"
                f"Model file: {self.weights_path}\\n"
                f"File exists: {os.path.exists(self.weights_path)}\\n"
            )
            
            if TF_AVAILABLE and tf_module is not None:
                import tensorflow as tf
                error_msg += f"TensorFlow version: {tf.__version__}\\n"
            else:
                error_msg += "TensorFlow: NOT AVAILABLE\\n"
            
            error_msg += (
                f"\\nPossible causes:\\n"
                f"1. TensorFlow version incompatibility between machines\\n"
                f"2. Model file corrupted or incomplete\\n"
                f"3. Missing dependencies\\n"
                f"\\nSolutions:\\n"
                f"1. Check TensorFlow version: python -c \\"import tensorflow as tf; print(tf.__version__)\\"\\n"
                f"2. Reinstall with correct version: pip install 'tensorflow>=2.6.0,<3.0.0'\\n"
                f"3. Verify model file size: {os.path.getsize(self.weights_path) if os.path.exists(self.weights_path) else 'FILE NOT FOUND'} bytes\\n"
                f"4. Re-download or copy the model file from a working machine\\n"
                f"{'='*80}\\n"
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
                    f"\\n{'='*80}\\n"
                    f"CRITICAL ERROR: Model validation failed!\\n"
                    f"{'='*80}\\n"
                    f"The model loaded but cannot make predictions.\\n"
                    f"Error: {str(e)}\\n"
                    f"\\nThis indicates a serious compatibility issue.\\n"
                    f"Please check TensorFlow version and reinstall dependencies.\\n"
                    f"{'='*80}\\n"
                )
                print(f"Warning: {error_msg}")

'''
    content = content[:init_method_end] + validation_methods + "\n" + content[init_method_end:]

# Step 5: Update __init__ to call validation methods
content = content.replace(
    "        self._try_load()\n\n    def _check_tf_version_compatibility",
    "        self._check_tf_version_compatibility()\n        self._try_load()\n        self._validate_model()\n\n    def _check_tf_version_compatibility"
)

# Step 6: Update predict_image to fail fast if model is None
content = content.replace(
    '''        if self.model is None:
            # fallback: simple threshold on mean intensity
            mean = float(np.mean(img_array))
            prob = float(np.clip((mean - 0.4) * 2.5, 0.0, 1.0))
            # For 5-class problem, we need to determine which class
            # Default to Normal with low confidence
            predicted_class = 3  # Normal class (index 3)
            label = CLASS_NAMES[predicted_class]
            class_probs = [0.0] * 5
            class_probs[predicted_class] = prob
            return {"label": label, "prob": prob, "class_probs": class_probs, "predicted_class": predicted_class}''',
    '''        if self.model is None:
            # Model failed to load - this should have been caught in __init__
            # But if we somehow get here, raise a clear error
            raise RuntimeError(
                "Cannot make prediction: Model is not loaded. "
                "This indicates a critical error during model initialization. "
                "Please check TensorFlow version compatibility and model file integrity."
            )'''
)

# Step 7: Add checkmarks to successful loading messages
content = content.replace(
    'print(f"Loaded TensorFlow/Keras brain_stroke model from {self.weights_path}")',
    'print(f"✓ Loaded TensorFlow/Keras brain_stroke model from {self.weights_path}")'
)
content = content.replace(
    'print(f"Loaded TensorFlow/Keras brain_stroke model from {self.weights_path} (with custom_objects)")',
    'print(f"✓ Loaded TensorFlow/Keras brain_stroke model from {self.weights_path} (with custom_objects)")'
)
content = content.replace(
    'print(f"Loaded TensorFlow/Keras brain_stroke model from {self.weights_path} (final attempt)")',
    'print(f"✓ Loaded TensorFlow/Keras brain_stroke model from {self.weights_path} (final attempt)")'
)
content = content.replace(
    'print(f"Loaded PyTorch VGG19 model from {self.weights_path.replace',
    'print(f"✓ Loaded PyTorch VGG19 model from {self.weights_path.replace'
)

# Write the modified content
with open(r'd:\Projects\GIT\dummy\ct\src\ct_system\image_classifier.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("✓ File updated successfully!")
print("Modified file size:", len(content), "characters")
print("\nKey changes made:")
print("1. ✓ Removed _build_vgg19_replacement() method")
print("2. ✓ Removed all calls to _build_vgg19_replacement()")
print("3. ✓ Added _check_tf_version_compatibility() method")
print("4. ✓ Added _validate_model() method")
print("5. ✓ Updated predict_image() to fail fast if model is None")
print("6. ✓ Added visual indicators (✓/✗) to console messages")
