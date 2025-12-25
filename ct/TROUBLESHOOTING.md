## Troubleshooting

### Model Not Working on Other Machines

If the system works on one machine but not on others, follow these steps:

#### Step 1: Run Environment Diagnostic

Run the diagnostic script on BOTH the working and non-working machines:

```bash
# On working machine
python verify_environment.py > working_laptop_report.txt

# On non-working machine  
python verify_environment.py > broken_laptop_report.txt
```

#### Step 2: Compare the Reports

Compare the two report files and look for differences in:

1. **Package Versions** - Especially TensorFlow, NumPy, Keras
2. **Model File MD5 Hash** - MUST be identical on both machines
3. **Model File Size** - Should be 212,112,160 bytes (202.28 MB)
4. **TensorFlow Version** - Should match the working machine exactly
5. **Model Loading Test** - Check if it succeeds or fails

#### Step 3: Common Issues and Solutions

**Issue: Different TensorFlow Versions**
```bash
# Install specific matching version
pip uninstall tensorflow
pip install tensorflow==2.20.0  # Or match version from working machine
```

**Issue: Model File Hash Mismatch**
- The model file is corrupted or different
- Solution: Copy `models/brain_stroke.h5` directly from the working machine
- DO NOT rely on Git for large files unless using Git LFS

**Issue: Model File Not Found**
```bash
# If using Git, install Git LFS and pull large files
git lfs install
git lfs pull
```

**Issue: Different NumPy Versions**
```bash
# Install matching NumPy version  
pip install numpy==2.0.2  # Or match version from working machine
```

**Issue: Module Import Errors**
```bash
# Reinstall all dependencies from scratch
pip uninstall -y -r requirements.txt
pip install -r requirements.txt
```

#### Step 4: Verify Model File Integrity

Check the model file hash on both machines:

```python
import hashlib

def check_model_hash():
    with open('models/brain_stroke.h5', 'rb') as f:
        md5 = hashlib.md5()
        for chunk in iter(lambda: f.read(4096), b""):
            md5.update(chunk)
        print(f"MD5: {md5.hexdigest()}")

check_model_hash()
```

The MD5 hash MUST be identical on all machines. If not, copy the file directly from the working machine.

#### Step 5: Quick Verification

After making changes, run the test script:

```bash
python test_model_loading.py
```

This will validate that the model loads and can make predictions correctly.
