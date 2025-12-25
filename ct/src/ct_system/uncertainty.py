"""Advanced uncertainty estimation utilities with Monte Carlo Dropout.

We provide a MC-dropout style wrapper if torch is available. Otherwise a small
bootstrap-like deterministic fallback is provided.
"""

import numpy as np

TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    pass


def estimate_uncertainty(model_callable, inputs, n_samples: int = 10, method="mc_dropout", **kwargs):
    """Estimate prediction and uncertainty with advanced methods.
    
    - model_callable: a callable that accepts inputs and returns a probability (0..1)
    - inputs: passed-through to model_callable
    - method: "mc_dropout", "ensemble", "bootstrap"
    - returns dict: {mean, std, samples, confidence_interval}
    """
    if TORCH_AVAILABLE and method == "mc_dropout":
        return _mc_dropout_uncertainty(model_callable, inputs, n_samples, **kwargs)
    elif method == "ensemble":
        return _ensemble_uncertainty(model_callable, inputs, n_samples, **kwargs)
    else:
        return _bootstrap_uncertainty(model_callable, inputs, n_samples, **kwargs)


def _mc_dropout_uncertainty(model_callable, inputs, n_samples: int = 10, **kwargs):
    """Monte Carlo Dropout uncertainty estimation."""
    if TORCH_AVAILABLE:
        model = model_callable
        # Enable dropout during inference only if model has train method
        if hasattr(model, 'train'):
            model.train()  # This enables dropout layers
        else:
            # If it's a function, just proceed with normal evaluation
            pass
        
        samples = []
        for _ in range(max(5, n_samples)):
            try:
                out = model(inputs, **kwargs)
                # Handle different output formats
                if hasattr(out, 'detach'):
                    val = float(out.detach().cpu().numpy())
                elif hasattr(out, 'item'):
                    val = float(out.item())
                else:
                    val = float(out)
                samples.append(val)
            except Exception as e:
                # Fallback value
                samples.append(0.0)
        
        arr = np.array(samples, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std())
        
        # Calculate 95% confidence interval
        confidence_interval = [
            float(np.percentile(arr, 2.5)),
            float(np.percentile(arr, 97.5))
        ]
        
        return {
            "mean": mean, 
            "std": std, 
            "samples": arr.tolist(),
            "confidence_interval": confidence_interval,
            "method": "mc_dropout"
        }
    
    # Fallback if torch not available
    return _bootstrap_uncertainty(model_callable, inputs, n_samples, **kwargs)


def _ensemble_uncertainty(model_callable, inputs, n_samples: int = 10, **kwargs):
    """Ensemble-based uncertainty estimation."""
    samples = []
    
    # If model_callable is a list of models, use them as ensemble
    if isinstance(model_callable, (list, tuple)):
        models = model_callable
    else:
        # Create ensemble by calling model_callable multiple times
        models = [model_callable] * max(5, n_samples)
    
    for model in models:
        try:
            if isinstance(model, (list, tuple)):
                # If it's still a list, take the first element
                model = model[0]
            
            val = float(model(inputs, **kwargs).get("prob", 0.0)) if hasattr(model, '__call__') else float(model)
            samples.append(val)
        except Exception:
            samples.append(0.0)
    
    arr = np.array(samples, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std())
    
    # Calculate 95% confidence interval
    confidence_interval = [
        float(np.percentile(arr, 2.5)),
        float(np.percentile(arr, 97.5))
    ]
    
    return {
        "mean": mean, 
        "std": std, 
        "samples": arr.tolist(),
        "confidence_interval": confidence_interval,
        "method": "ensemble"
    }


def _bootstrap_uncertainty(model_callable, inputs, n_samples: int = 10, **kwargs):
    """Bootstrap-like deterministic uncertainty estimation."""
    samples = []
    for _ in range(max(5, n_samples)):
        try:
            result = model_callable(inputs, **kwargs)
            if isinstance(result, dict):
                val = float(result.get("prob", 0.0))
            elif hasattr(result, '__getitem__'):
                val = float(result[0]) if len(result) > 0 else 0.0
            else:
                val = float(result)
            samples.append(val)
        except Exception:
            samples.append(0.0)
    
    arr = np.array(samples, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std())
    
    # Calculate 95% confidence interval
    confidence_interval = [
        float(np.percentile(arr, 2.5)),
        float(np.percentile(arr, 97.5))
    ]
    
    return {
        "mean": mean, 
        "std": std, 
        "samples": arr.tolist(),
        "confidence_interval": confidence_interval,
        "method": "bootstrap"
    }


class UncertaintyEstimator:
    """Advanced uncertainty estimator with multiple methods."""
    
    def __init__(self, method="mc_dropout"):
        self.method = method
        self.samples_collected = []
    
    def estimate(self, model_callable, inputs, n_samples: int = 10, **kwargs):
        """Estimate uncertainty using the specified method."""
        result = estimate_uncertainty(model_callable, inputs, n_samples, self.method, **kwargs)
        self.samples_collected.extend(result.get("samples", []))
        return result
    
    def get_calibration_info(self):
        """Get calibration information based on collected samples."""
        if not self.samples_collected:
            return {"status": "no_samples"}
        
        arr = np.array(self.samples_collected)
        return {
            "total_samples": len(arr),
            "mean_uncertainty": float(arr.std()),
            "median_prediction": float(np.median(arr)),
            "prediction_std": float(arr.std())
        }


def calibrated_uncertainty(uncertainty_result: dict, calibration_factor: float = 1.0) -> dict:
    """Apply calibration to uncertainty estimates."""
    calibrated = uncertainty_result.copy()
    if "std" in calibrated:
        calibrated["std"] = float(calibrated["std"] * calibration_factor)
    if "confidence_interval" in calibrated:
        ci = calibrated["confidence_interval"]
        calibrated["confidence_interval"] = [
            float(ci[0] * calibration_factor),
            float(ci[1] * calibration_factor)
        ]
    return calibrated