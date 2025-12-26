import os
import sys

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ct_system import preprocessing, unet


def test_preprocess_and_unet():
    # create a dummy image
    import numpy as np
    img = np.zeros((128, 128), dtype=float)
    img[40:80, 50:90] = 1.0
    # save temporarily
    p = os.path.join(os.path.dirname(__file__), "tmp_test.png")
    from PIL import Image
    Image.fromarray((img * 255).astype('uint8')).save(p)

    arr = preprocessing.preprocess_for_model(p, target_size=(128, 128))
    seg = unet.UNetSegmenter()
    seg.load(None)
    mask = seg.predict(arr)
    assert mask.shape == (128, 128)
    assert mask.max() <= 1.0
    os.remove(p)