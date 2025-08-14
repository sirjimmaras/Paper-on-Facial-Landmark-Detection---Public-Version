import torch
import torch.nn as nn
import torchvision
import dlib
import numpy as np
from PIL import Image, ImageDraw
from math import sqrt
import os
from typing import Tuple

# Class representing a rectangle with left, top, right, bottom coordinates
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self): 
        # Compute width of rectangle
        return self.right - self.left
    
    @property
    def height(self): 
        # Compute height of rectangle
        return self.bottom - self.top

# Class to hold detected face data: bounding rectangle and landmark points
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        # points is a tuple of (x, y) landmark coordinates
        self.points = points or ()

# Base backend class interface (empty detect method)
class Backend:
    def detect(self, img): 
        pass

# Attention module used in transformer model
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim = 128
        self.num_heads = 4
        # Ensure feature dimension is divisible by number of heads
        assert self.feature_dim % self.num_heads == 0, "num_heads must divide feature_dim."
        # Linear projection for queries, keys, and values concatenated
        self.qkv_proj = nn.Linear(self.feature_dim, self.feature_dim * 3)
        # Output projection after attention
        self.out_proj = nn.Linear(self.feature_dim, self.feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, feature_dim]
        B, N, C = x.shape
        # Project input to q, k, v and reshape for multi-head attention
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Separate queries, keys, values
        # Compute scaled dot-product attention scores
        attn = (q @ k.transpose(-2, -1)) / sqrt(C // self.num_heads)
        attn = torch.softmax(attn, dim=-1)  # Softmax along last dimension
        # Apply attention weights to values
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # Project output back to feature dimension
        return self.out_proj(out)

# Simplified transformer block with attention and MLP
class SimpleTransformer(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        # Layer normalization before attention and MLP
        self.norm = nn.LayerNorm(self.feature_dim)
        self.attn = Attention()
        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim * 4),
            nn.GELU(),
            nn.Linear(self.feature_dim * 4, self.feature_dim)
        )

    def forward(self, tokens: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # Apply attention and residual connection on tokens
        tokens = self.norm(tokens + self.attn(tokens))
        # Apply MLP and residual connection on tokens
        tokens = self.norm(tokens + self.mlp(tokens))
        # Apply attention and residual connection on features
        features = self.norm(features + self.attn(features))
        return tokens, features

# Decoder to predict landmarks from feature tokens
class FeatureDecoder(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        # Single learnable embedding token for landmarks
        self.landmark_token = nn.Embedding(1, self.feature_dim)
        self.transformer = SimpleTransformer()
        # Final linear layer outputs 68 landmarks * 2 coordinates
        self.landmark_head = nn.Linear(self.feature_dim, 68 * 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Expand landmark token to batch size
        tokens = self.landmark_token.weight.unsqueeze(0).expand(features.size(0), -1, -1)
        # Pass tokens and features through transformer
        tokens, _ = self.transformer(tokens, features)
        # Predict landmarks from first token; remove batch dimension
        return self.landmark_head(tokens[:, 0, :]).squeeze(0)

# Full model for face landmark detection
class OptimizedFaceXFormer(nn.Module):
    feature_dim = 128

    # Internal normalizer to project backbone features to feature_dim
    class FeatureMapNormalizer(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.proj = nn.Linear(input_dim, OptimizedFaceXFormer.feature_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            print(f"FeatureMapNormalizer input shape: {x.shape}")
            # Unsqueeze to add sequence dimension for transformer compatibility
            x = self.proj(x.unsqueeze(1))  # [batch, 1, feature_dim]
            print(f"After proj shape: {x.shape}")
            return x

    def __init__(self):
        super().__init__()
        try:
            # Load pretrained MobileNetV3 small backbone without final layer
            mobilenet = torchvision.models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        except Exception as e:
            print(f"Error loading MobileNetV3 weights: {e}")
            raise
        self.backbone = nn.Sequential(*list(mobilenet.children())[:-1])
        # Feature normalizer projects 576 channels to feature_dim
        self.normalizer = self.FeatureMapNormalizer(576)  # MobileNetV3-Small outputs 576 channels
        self.decoder = FeatureDecoder()

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        print(f"Input image shape: {img.shape}")
        # Extract backbone features [batch, channels, 1, 1]
        features = self.backbone(img)
        print(f"Backbone output shape: {features.shape}")
        # Remove last two spatial dimensions, leaving [batch, channels]
        features = features.squeeze(-1).squeeze(-1)
        print(f"Squeezed features shape: {features.shape}")
        # Normalize and project features
        features = self.normalizer(features)  # [batch, 1, feature_dim]
        print(f"Normalized features shape: {features.shape}")
        # Decode landmarks from features
        return self.decoder(features)

# Backend class that handles image preprocessing, detection, and model loading
class OptimizedFaceXFormerBackend(Backend):
    def __init__(self):
        # Use GPU if available else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        try:
            # Initialize dlib frontal face detector
            self.face_detector = dlib.get_frontal_face_detector()
        except Exception as e:
            print(f"Error initializing dlib face detector: {e}")
            raise
        # Compose image preprocessing: resize, to tensor, normalize
        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        # Initialize model and load to device
        self.model = OptimizedFaceXFormer().to(self.device)
        self.model.eval()
        # If on CPU, apply dynamic quantization to speed up inference
        if self.device == "cpu":  # Quantization only on CPU
            try:
                self.model = torch.quantization.quantize_dynamic(self.model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
                print("Model quantized for CPU")
            except Exception as e:
                print(f"Error quantizing model: {e}")

    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        try:
            # Detect faces using dlib detector, input as numpy array
            rects = self.face_detector(np.array(img))
            print(f"Detected {len(rects)} faces")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()
        # Initialize list of FaceData placeholders
        faces = [FaceData()] * len(rects)
        # Process each detected face rectangle
        for face_idx, rect in enumerate(rects):
            # Convert dlib rect to Rectangle class
            rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            # Dilate bounding box by 25% on all sides for margin
            width_dilation, height_dilation = rect.width * 0.25, rect.height * 0.25
            rect.left = max(0, int(rect.left - width_dilation))
            rect.top = max(0, int(rect.top - height_dilation))
            rect.right = min(img_width, int(rect.right + width_dilation))
            rect.bottom = min(img_height, int(rect.bottom + height_dilation))
            # Crop and transform image region for model input
            cropped_img = img.crop((rect.left, rect.top, rect.right, rect.bottom))
            cropped_img = self.transform(cropped_img).unsqueeze(0).to(self.device)
            print(f"Cropped image shape: {cropped_img.shape}")
            with torch.no_grad():
                try:
                    # Run model inference on cropped face
                    output = self.model(cropped_img)
                    print(f"Model output shape: {output.shape}")
                except Exception as e:
                    print(f"Error in model inference: {e}")
                    continue
            # Convert model output to landmark coordinates within the original image
            points = ((output.view(-1, 68, 2) + 1) * torch.tensor([rect.width, rect.height], device=self.device).view(1, 1, 2) - 1) / 2
            # Translate landmarks by rectangle top-left coordinates and round
            points = [(int(round(rect.left + p[0].item())), int(round(rect.top + p[1].item()))) for p in points[0]]
            # Store results in FaceData instance
            faces[face_idx] = FaceData(rect, tuple(points))
        # Return tuple of detected faces with landmarks
        return tuple(faces)

# Main execution block to run face detection and save visualization
if __name__ == "__main__":
    # Initialize detection backend
    try:
        backend = OptimizedFaceXFormerBackend()
    except Exception as e:
        print(f"Error initializing backend: {e}")
        exit(1)
    
    # Path to input image inside facexformer folder
    img_path = "sample.jpg"
    try:
        # Load input image and convert to RGB
        img = Image.open(img_path).convert("RGB")
    except FileNotFoundError:
        print(f"Error: {img_path} not found. Place a face image named 'sample.jpg' in models/facexformer/.")
        exit(1)
    except Exception as e:
        print(f"Error loading image: {e}")
        exit(1)
    
    # Perform face landmark detection
    try:
        faces = backend.detect(img)
    except Exception as e:
        print(f"Error during detection: {e}")
        exit(1)
    
    # Draw detected landmarks on the original image
    draw = ImageDraw.Draw(img)
    for face in faces:
        for x, y in face.points:
            # Draw small red ellipse around each landmark point
            draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    # Define output file path
    output_path = "failed_output.jpg"
    try:
        # Save image with landmarks drawn
        img.save(output_path)
    except Exception as e:
        print(f"Error saving output image: {e}")
        exit(1)
    
    # Print number of landmarks detected for each face
    for i, face in enumerate(faces):
        print(f"Face {i+1}: {len(face.points)} landmarks")
    print(f"Output saved to {output_path}")
