# Quick Start: Diagnosing Cross-Machine Issues

## The Problem
Your brain stroke detection system works on your laptop but not on other laptops.

## The Solution
I've added diagnostic tools to identify the exact difference between machines.

## Step 1: Run Diagnostic on BOTH Laptops

### On YOUR laptop (working):
```bash
cd d:\Projects\GIT\dummy\ct
python verify_environment.py > working_laptop.txt
```

### On the OTHER laptop (not working):
```bash
cd d:\Projects\GIT\dummy\ct  
python verify_environment.py > broken_laptop.txt
```

## Step 2: Compare the Files

Transfer both `working_laptop.txt` and `broken_laptop.txt` to one machine and compare them.

**Focus on these key items**:

1. **Model MD5 Hash** - MUST be exactly: `803b241f7fa4a31624434e38795ae140`
   - If different → Model file is corrupted, copy from working machine

2. **TensorFlow Version** - Should be: `2.20.0`
   - If different → Install matching version: `pip install tensorflow==2.20.0`

3. **NumPy Version** - Should be: `2.0.2`
   - If different → Install matching version: `pip install numpy==2.0.2`

4. **Model Loading Test** - Should say: `✓ Model loaded successfully!`
   - If failed → Check the error message for specific issues

## Step 3: Fix the Issue

### If MD5 Hash is Different (MOST LIKELY ISSUE)
The model file `models/brain_stroke.h5` is corrupted or different.

**Solution**: Copy the entire `models/` folder from your working laptop to the broken laptop.

### If TensorFlow Version is Different
```bash
pip uninstall tensorflow
pip install tensorflow==2.20.0
```

### If NumPy Version is Different  
```bash
pip install numpy==2.0.2
```

## Step 4: Verify Fix
After making changes, run on the fixed laptop:
```bash
python test_model_loading.py
```

Should see: `✓ ALL TESTS PASSED!`

## Need More Help?
See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for detailed troubleshooting steps.
