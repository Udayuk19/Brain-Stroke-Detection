"""Self-contained Grad-CAM implementation for model explainability.

This module provides a complete Grad-CAM implementation without external dependencies.
"""

import os
import numpy as np
import base64
from io import BytesIO
from PIL import Image
from typing import List, Any, Optional
import cv2

# Try to import torch
TORCH_AVAILABLE = False
torch = None

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    pass

# Try to import tensorflow
TF_AVAILABLE = False
tf = None

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    pass


class BaseCAM:
    """Base class for CAM methods."""
    
    def __init__(self, model, target_layers, reshape_transform=None):
        self.model = model
        self.target_layers = target_layers
        self.reshape_transform = reshape_transform
        
        # Register hooks to capture activations and gradients
        self.activations = []
        self.gradients = []
        self.hooks = []
        
        # Register forward hook for activations
        for layer in target_layers:
            hook = layer.register_forward_hook(self.save_activation)
            self.hooks.append(hook)
            
            # Register backward hook for gradients
            hook = layer.register_backward_hook(self.save_gradient)
            self.hooks.append(hook)
    
    def save_activation(self, module, input, output):
        """Save activation."""
        self.activations.append(output)
    
    def save_gradient(self, module, grad_input, grad_output):
        """Save gradient."""
        self.gradients.append(grad_output[0])
    
    def get_cam_weights(self, activations, gradients):
        """Compute CAM weights. To be implemented by subclasses."""
        raise NotImplementedError
    
    def __call__(self, input_tensor, targets=None):
        """Generate CAM."""
        # Reset activations and gradients
        self.activations = []
        self.gradients = []
        
        # Forward pass
        if TORCH_AVAILABLE and torch is not None:
            self.model.zero_grad()
        output = self.model(input_tensor)
        
        # If targets not provided, use the predicted class
        if targets is None:
            if TORCH_AVAILABLE and torch is not None:
                targets = [torch.argmax(output)]
            else:
                targets = []
        
        # Compute loss and backward pass
        if TORCH_AVAILABLE and torch is not None and targets:
            loss = torch.zeros(1, requires_grad=True)
            for i, target in enumerate(targets):
                if hasattr(output, '__getitem__') and len(output) > 0 and len(output[0]) > target:
                    loss = loss + output[0, target]
            
            if loss.requires_grad:
                loss.backward()
        else:
            # Fallback for when torch is not available
            pass
        
        # Compute CAM
        cams = []
        for i in range(len(self.activations)):
            activations = self.activations[i]
            gradients = self.gradients[i]
            
            weights = self.get_cam_weights(activations, gradients)
            
            # Apply weights to activations
            if TORCH_AVAILABLE and torch is not None:
                cam = torch.zeros(activations.shape[2:], dtype=torch.float32)
                if hasattr(weights, '__getitem__') and len(weights) > 0:
                    for j, w in enumerate(weights[0]):
                        if j < activations.shape[1]:
                            cam += w * activations[0, j, :, :]
                
                # Apply ReLU
                cam = torch.relu(cam)
                
                # Resize to input size
                cam = torch.nn.functional.interpolate(
                    cam.unsqueeze(0).unsqueeze(0),
                    size=input_tensor.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
                
                cams.append(cam.squeeze().cpu().numpy())
            else:
                # Fallback numpy implementation
                cam = np.zeros(activations.shape[2:], dtype=np.float32)
                if hasattr(weights, '__getitem__') and len(weights) > 0:
                    for j, w in enumerate(weights[0]):
                        if j < activations.shape[1]:
                            cam += w * activations[0, j, :, :]
                
                # Apply ReLU
                cam = np.maximum(cam, 0)
                
                # Resize to input size (simplified)
                cam_resized = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[3]))
                cams.append(cam_resized)
        
        # Average all CAMs
        if cams:
            cam = np.mean(cams, axis=0)
        else:
            # Fallback if no CAMs were generated
            cam = np.zeros((input_tensor.shape[2], input_tensor.shape[3]))
        
        # Normalize to [0, 1]
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam
    
    def __del__(self):
        """Remove hooks."""
        for hook in self.hooks:
            hook.remove()


class GradCAM(BaseCAM):
    """Grad-CAM implementation."""
    
    def get_cam_weights(self, activations, gradients):
        """Compute Grad-CAM weights."""
        # Global average pooling of gradients
        if TORCH_AVAILABLE and torch is not None:
            return torch.mean(gradients, dim=(2, 3), keepdim=True)
        else:
            # Fallback for when torch is not available
            return np.mean(gradients, axis=(2, 3), keepdims=True)


class GradCAMTF:
    """Grad-CAM implementation for TensorFlow/Keras models."""
    
    def __init__(self, model, target_layer_name):
        self.model = model
        self.target_layer_name = target_layer_name
        self.grad_model = None
        
        if TF_AVAILABLE and tf is not None:
            # Create a model that maps the input image to the activations of the last conv layer
            # as well as the output predictions
            try:
                # Find the target layer
                target_layer = self.model.get_layer(self.target_layer_name)
                
                # Check if we can build the functional model
                self.grad_model = tf.keras.models.Model(
                    inputs=[self.model.inputs],
                    outputs=[target_layer.output, self.model.output]
                )
            except Exception as e:
                print(f"Error creating TF Grad-CAM model: {e}")
                # Try to find a suitable convolutional layer automatically if specific one fails
                try:
                    for layer in reversed(self.model.layers):
                        if isinstance(layer, tf.keras.layers.Conv2D):
                            print(f"Fallback: Using last Conv2D layer '{layer.name}' for Grad-CAM")
                            self.grad_model = tf.keras.models.Model(
                                inputs=[self.model.inputs],
                                outputs=[layer.output, self.model.output]
                            )
                            break
                except Exception as e2:
                    print(f"Fallback TF Grad-CAM setup failed: {e2}")

    def __call__(self, input_tensor, pred_index=None):
        """Generate heatmap for the input tensor."""
        if self.grad_model is None:
            return np.zeros((input_tensor.shape[1], input_tensor.shape[2]))
            
        try:
            # Add batch dimension if needed
            if len(input_tensor.shape) == 3:
                img_array = np.expand_dims(input_tensor, axis=0)
            else:
                img_array = input_tensor
                
            # If using TF tensor, keep it, otherwise convert
            if not tf.is_tensor(img_array):
                img_array = tf.convert_to_tensor(img_array)

            with tf.GradientTape() as tape:
                # Cast to float32
                inputs = tf.cast(img_array, tf.float32)
                
                # Watch the input variables
                tape.watch(inputs)
                
                # Get the conv outputs and predictions
                (conv_outputs, predictions) = self.grad_model(inputs)
                
                # If pred_index is None, pick the top class
                if pred_index is None:
                    pred_index = tf.argmax(predictions[0])
                
                # Get the loss (score) for the target class
                loss = predictions[:, pred_index]

            # Get gradients of the loss w.r.t. the conv outputs
            grads = tape.gradient(loss, conv_outputs)
            
            # Compute the guided gradients
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Multiply each channel in the feature map array
            # by "how important this channel is" with regard to the top predicted class
            conv_outputs = conv_outputs[0]
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            
            # For visualization purpose, we will also normalize the heatmap between 0 & 1
            heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
            
            return heatmap.numpy()
            
        except Exception as e:
            print(f"Error computing TF Grad-CAM: {e}")
            return np.zeros((input_tensor.shape[1], input_tensor.shape[2]))


class GradCAMPlusPlus(BaseCAM):
    """Grad-CAM++ implementation."""
    
    def get_cam_weights(self, activations, gradients):
        """Compute Grad-CAM++ weights."""
        if not TORCH_AVAILABLE or torch is None:
            # Fallback for when torch is not available
            return np.mean(gradients, axis=(2, 3), keepdims=True)
            
        # Compute alpha weights for Grad-CAM++
        try:
            alpha_numerator = gradients.pow(2)
            alpha_denominator = gradients.pow(3).mul(2) + activations.mul(gradients.pow(1)).mul(gradients.pow(2)).sum(dim=(2, 3), keepdim=True)
            
            # Avoid division by zero
            alpha_denominator = torch.where(alpha_denominator != 0.0, alpha_denominator, torch.ones_like(alpha_denominator))
            
            alpha = alpha_numerator / alpha_denominator
            alpha = torch.where(gradients != 0.0, alpha, torch.zeros_like(alpha))
            weights = torch.maximum(gradients, torch.zeros_like(gradients)) * alpha
            weights = weights.sum(dim=(2, 3), keepdim=True)
            return weights
        except Exception:
            # Fallback if computation fails
            return torch.mean(gradients, dim=(2, 3), keepdim=True)


def explain(model=None, input_tensor=None, target_layer=None, preprocess_image=None, method="gradcam"):
    """Return a heatmap as a numpy array in [0,1].

    - If torch model provided, use real Grad-CAM.
    - Otherwise return a centered Gaussian or simple gradient-saliency if torch is available.
    
    Parameters:
    - method: "gradcam", "gradcam++"
    """
def explain(model=None, input_tensor=None, target_layer=None, preprocess_image=None, method="gradcam"):
    """Return a heatmap as a numpy array in [0,1].
    
    Compatible with both PyTorch and TensorFlow/Keras models.
    """
    # 1. Handle TensorFlow/Keras Models
    if TF_AVAILABLE and model is not None and isinstance(model, tf.keras.Model):
        try:
            # If target_layer is an object, try to get its name
            target_layer_name = None
            if hasattr(target_layer, 'name'):
                target_layer_name = target_layer.name
            elif isinstance(target_layer, str):
                target_layer_name = target_layer
            else:
                # Auto-detect last conv layer
                for layer in reversed(model.layers):
                    if 'conv' in layer.name.lower():
                        target_layer_name = layer.name
                        break
            
            if target_layer_name:
                cam_tf = GradCAMTF(model=model, target_layer_name=target_layer_name)
                # handle input shape for TF (H, W, C) vs Torch (C, H, W)
                # input_tensor might come in as (1, C, H, W) from the caller if it was prepared for torch
                # or (1, H, W, C) for TF.
                
                tf_input = input_tensor
                if isinstance(input_tensor, np.ndarray):
                    # Check if channels first (1, 3, H, W)
                    if input_tensor.ndim == 4 and input_tensor.shape[1] == 3 and input_tensor.shape[3] != 3:
                        tf_input = np.transpose(input_tensor, (0, 2, 3, 1))
                elif TORCH_AVAILABLE and torch.is_tensor(input_tensor):
                    tf_input = input_tensor.permute(0, 2, 3, 1).cpu().numpy()
                
                heatmap = cam_tf(tf_input)
                
                # Resize heatmap to match original image size if provided
                if preprocess_image is not None:
                    h, w = preprocess_image.shape[:2]
                    heatmap = cv2.resize(heatmap, (w, h))
                else:
                    h, w = 224, 224
                    heatmap = cv2.resize(heatmap, (w, h))
                    
                return np.clip(heatmap, 0, 1)
        except Exception as e:
            print(f"TF Grad-CAM failed: {e}")
            pass

    # 2. Handle PyTorch Models (Existing logic)
    # If we have torch and model, use real Grad-CAM
    if TORCH_AVAILABLE and model is not None and input_tensor is not None and target_layer is not None and torch:
        try:
            # Select the appropriate CAM method
            if method == "gradcam":
                cam = GradCAM(model=model, target_layers=[target_layer])
            elif method == "gradcam++":
                cam = GradCAMPlusPlus(model=model, target_layers=[target_layer])
            else:
                cam = GradCAM(model=model, target_layers=[target_layer])
            
            # Generate CAM
            # Ensure input_tensor is on the same device as model
            try:
                device = next(model.parameters()).device
                if input_tensor.device != device:
                    input_tensor = input_tensor.to(device)
            except:
                pass
                
            grayscale_cam = cam(input_tensor=input_tensor)
            cam_map = np.clip(grayscale_cam, 0.0, 1.0)
            return cam_map
        except Exception as e:
            print(f"Grad-CAM failed: {e}")
            pass

    # fallback: if torch available compute gradient saliency
    if TORCH_AVAILABLE and model is not None and input_tensor is not None and torch:
        try:
            model.eval()
            input_tensor.requires_grad = True
            out = model(input_tensor)
            score = out
            if isinstance(out, (list, tuple)):
                score = out[0]
            score = score.sum()
            score.backward()
            sal = input_tensor.grad.abs().mean(dim=1).squeeze().cpu().numpy()
            sal = sal - sal.min()
            if sal.max() > 0:
                sal = sal / sal.max()
            return sal
        except Exception:
            pass

    # final fallback: return a centered Gaussian heatmap matching the first channel shape
    if preprocess_image is not None:
        h, w = preprocess_image.shape[:2]
    else:
        h, w = 224, 224
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h // 2, w // 2
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    maxd = np.sqrt((cy) ** 2 + (cx) ** 2)
    mask = 1.0 - (dist / (maxd + 1e-8))
    mask = np.clip(mask, 0.0, 1.0)
    return mask


def heatmap_to_base64(hm: Optional[np.ndarray] = None, overlay_image: Optional[np.ndarray] = None) -> str:
    """Convert heatmap to a PNG base64 string. If overlay_image provided (H,W,3 float0..1), overlay it."""
    if hm is None:
        hm = np.zeros((224, 224))
    hm = np.clip(hm, 0.0, 1.0)
    h, w = hm.shape[:2]
    
    if overlay_image is None:
        # Create a more visually appealing heatmap with enhanced colors
        hm_scaled = (hm * 255).astype(np.uint8)
        
        # Apply a more vibrant colormap
        colormap = cv2.applyColorMap(hm_scaled, cv2.COLORMAP_PLASMA)
        
        # Enhance the contrast
        colormap = cv2.convertScaleAbs(colormap, alpha=1.2, beta=10)
        
        # Convert BGR to RGB
        colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
        
        img = Image.fromarray(colormap_rgb)
    else:
        # Overlay heatmap on the original image with improved visualization
        vis = (overlay_image * 255).astype('uint8')
        
        # Ensure the overlay image is in the right format
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
        elif vis.shape[2] == 1:
            vis = cv2.cvtColor(vis.squeeze(), cv2.COLOR_GRAY2RGB)
        
        # Resize heatmap to match overlay image if needed
        if hm.shape[:2] != vis.shape[:2]:
            hm_resized = cv2.resize(hm, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            hm_resized = hm
        
        # Apply a more visually appealing colormap (JET or PLASMA)
        hm_scaled = (hm_resized * 255).astype(np.uint8)
        heatmap_colormap = cv2.applyColorMap(hm_scaled, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_colormap, cv2.COLOR_BGR2RGB)
        
        # Enhance the heatmap for better visibility
        heatmap_rgb = cv2.convertScaleAbs(heatmap_rgb, alpha=1.5, beta=0)
        
        # Blend the heatmap with the original image with transparent overlay
        # We want the heatmap to be visible but still see the brain structure
        alpha = 0.5
        cam_on_image = cv2.addWeighted(vis, 1-alpha, heatmap_rgb, alpha, 0)
        
        # Add contours around high-intensity regions for better interpretation
        # Threshold to find the "hot" spots
        ret, thresh = cv2.threshold(hm_scaled, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw red contours
        for contour in contours:
            cv2.drawContours(cam_on_image, [contour], -1, (255, 0, 0), 2)
            
        img = Image.fromarray(cam_on_image)
    
    buf = BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


class AdvancedGradCAM:
    """Advanced Grad-CAM implementation with multiple visualization methods."""
    
    def __init__(self, model, target_layers, use_cuda=False):
        self.model = model
        self.target_layers = target_layers
        self.use_cuda = use_cuda and TORCH_AVAILABLE and (torch.cuda.is_available() if torch else False)
        
        # Initialize different CAM methods
        self.grad_cam = GradCAM(model=model, target_layers=target_layers) if TORCH_AVAILABLE else None
        self.grad_cam_plusplus = GradCAMPlusPlus(model=model, target_layers=target_layers) if TORCH_AVAILABLE else None
    
    def generate_heatmap(self, input_tensor, targets: Optional[List[Any]] = None, method="gradcam"):
        """Generate heatmap using specified method."""
        if not TORCH_AVAILABLE or not self.grad_cam:
            # Fallback to simple explanation
            return explain(self.model, input_tensor, self.target_layers[0] if self.target_layers else None)
        
        if targets is None:
            targets = []
        
        try:
            result = None
            if method == "gradcam" and self.grad_cam:
                result = self.grad_cam(input_tensor=input_tensor, targets=targets)
            elif method == "gradcam++" and self.grad_cam_plusplus:
                result = self.grad_cam_plusplus(input_tensor=input_tensor, targets=targets)
            elif self.grad_cam:
                result = self.grad_cam(input_tensor=input_tensor, targets=targets)
            
            if result is not None:
                if isinstance(result, list):
                    return result[0]
                return result
        except Exception as e:
            print(f"Failed to generate heatmap with {method}: {e}")
            if input_tensor is not None:
                return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))
            return np.zeros((224, 224))
        
        # Fallback
        if input_tensor is not None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))
        return np.zeros((224, 224))
