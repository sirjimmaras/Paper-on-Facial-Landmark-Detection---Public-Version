import torch
import torch.nn as nn
import torchvision
import dlib
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple
import cv2
from scipy.spatial import Delaunay
from math import sqrt

# Rectangle class to represent bounding boxes with convenient width and height properties
class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self): 
        # Calculate width from bounding box coordinates
        return self.right - self.left
    
    @property
    def height(self): 
        # Calculate height from bounding box coordinates
        return self.bottom - self.top

# FaceData holds a detected face's bounding rectangle and landmark points
class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        # points is a tuple of 2D coordinates representing facial landmarks
        self.points = points or ()

# Multi-head Attention module used in the transformer architecture
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim = 128
        self.num_heads = 4
        # Ensure feature_dim is divisible by number of attention heads
        assert self.feature_dim % self.num_heads == 0, "num_heads must divide feature_dim."
        # Linear projection layer to generate query, key, and value vectors simultaneously
        self.qkv_proj = nn.Linear(self.feature_dim, self.feature_dim * 3)
        # Output projection layer
        self.out_proj = nn.Linear(self.feature_dim, self.feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape  # Batch size, sequence length, embedding dimension
        # Project input to queries, keys, and values; reshape for multi-head attention
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Separate Q, K, V tensors
        # Compute scaled dot-product attention scores
        attn = (q @ k.transpose(-2, -1)) / sqrt(C // self.num_heads)
        # Apply softmax to obtain attention weights
        attn = torch.softmax(attn, dim=-1)
        # Weighted sum of values using attention weights
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # Final linear projection of concatenated heads
        return self.out_proj(out)

# Simple Transformer block with attention and MLP layers with layer normalization
class SimpleTransformer(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        # Layer normalization before attention and MLP blocks
        self.norm = nn.LayerNorm(self.feature_dim)
        self.attn = Attention()
        # MLP consists of two linear layers with GELU activation in between
        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim * 4),
            nn.GELU(),
            nn.Linear(self.feature_dim * 4, self.feature_dim)
        )

    def forward(self, tokens: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # Residual connection with normalization after attention on tokens
        tokens = self.norm(tokens + self.attn(tokens))
        # Residual connection with normalization after MLP on tokens
        tokens = self.norm(tokens + self.mlp(tokens))
        # Residual connection with normalization after attention on features
        features = self.norm(features + self.attn(features))
        return tokens, features

# Decoder that predicts facial landmarks from feature vectors
class FeatureDecoder(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        # Landmark token embedding used as input to the transformer decoder
        self.landmark_token = nn.Embedding(1, self.feature_dim)
        self.transformer = SimpleTransformer()
        # Linear layer predicting 68 landmarks each with (x, y) coordinates
        self.landmark_head = nn.Linear(self.feature_dim, 68 * 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Expand landmark token embedding to batch size
        tokens = self.landmark_token.weight.unsqueeze(0).expand(features.size(0), -1, -1)
        # Pass tokens and features through transformer
        tokens, _ = self.transformer(tokens, features)
        # Predict landmarks and squeeze batch dimension
        return self.landmark_head(tokens[:, 0, :]).squeeze(0)

# Main model combining MobileNet backbone, feature normalization, and decoder
class OptimizedFaceXFormer(nn.Module):
    feature_dim = 128

    # Inner class to normalize feature maps output by backbone to fixed feature dimension
    class FeatureMapNormalizer(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            # Linear projection to reduce/increase feature dimension
            self.proj = nn.Linear(input_dim, OptimizedFaceXFormer.feature_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Add sequence dimension and apply linear projection
            x = self.proj(x.unsqueeze(1))
            return x

    def __init__(self):
        super().__init__()
        try:
            # Load pretrained MobileNetV3 Small backbone
            mobilenet = torchvision.models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        except Exception as e:
            print(f"Error loading MobileNetV3 weights: {e}")
            raise
        # Remove classifier layers, keep feature extractor layers only
        self.backbone = nn.Sequential(*list(mobilenet.children())[:-1])
        # Normalizer to map backbone features to fixed dimension
        self.normalizer = self.FeatureMapNormalizer(576)
        # Decoder to predict landmarks from features
        self.decoder = FeatureDecoder()

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # Extract features using backbone CNN
        features = self.backbone(img)
        # Remove spatial dimensions (1x1) via squeeze
        features = features.squeeze(-1).squeeze(-1)
        # Normalize feature maps to fixed dimension
        features = self.normalizer(features)
        # Decode normalized features to landmarks
        return self.decoder(features)

# Backend class to handle face detection and landmark prediction
class OptimizedFaceXFormerBackend:
    def __init__(self):
        # Select device: CUDA if available else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        try:
            # Initialize dlib frontal face detector
            self.face_detector = dlib.get_frontal_face_detector()
        except Exception as e:
            print(f"Error initializing dlib face detector: {e}")
            raise
        # Image preprocessing transformations for model input
        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),  # Resize crop to model input size
            torchvision.transforms.ToTensor(),  # Convert to tensor
            # Normalize with ImageNet mean and std
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        # Instantiate the model and move to device
        self.model = OptimizedFaceXFormer().to(self.device)
        self.model.eval()  # Set model to evaluation mode
        # Quantize model if using CPU for performance gain
        if self.device == "cpu":
            try:
                self.model = torch.quantization.quantize_dynamic(self.model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
                print("Model quantized for CPU")
            except Exception as e:
                print(f"Error quantizing model: {e}")

    def detect(self, img: Image) -> Tuple[FaceData]:
        # Get image dimensions
        img_width, img_height = img.size
        try:
            # Detect face bounding boxes in the image using dlib detector
            rects = self.face_detector(np.array(img))
            print(f"Detected {len(rects)} faces")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()
        # Initialize list to store detected faces
        faces = [FaceData()] * len(rects)
        # Iterate over detected faces
        for face_idx, rect in enumerate(rects):
            # Convert dlib rectangle to custom Rectangle object
            rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            # Dilate rectangle by 25% on each side for better crop
            width_dilation, height_dilation = rect.width * 0.25, rect.height * 0.25
            rect.left = max(0, int(rect.left - width_dilation))
            rect.top = max(0, int(rect.top - height_dilation))
            rect.right = min(img_width, int(rect.right + width_dilation))
            rect.bottom = min(img_height, int(rect.bottom + height_dilation))
            # Crop and preprocess the face region
            cropped_img = img.crop((rect.left, rect.top, rect.right, rect.bottom))
            cropped_img = self.transform(cropped_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                try:
                    # Run the model to predict landmarks for the cropped face
                    output = self.model(cropped_img)
                except Exception as e:
                    print(f"Error in model inference: {e}")
                    continue
            # Rescale and translate output landmarks back to original image coordinates
            points = ((output.view(-1, 68, 2) + 1) * torch.tensor([rect.width, rect.height], device=self.device).view(1, 1, 2) - 1) / 2
            points = [(int(round(rect.left + p[0].item())), int(round(rect.top + p[1].item()))) for p in points[0]]
            # Store detected face data with landmarks
            faces[face_idx] = FaceData(rect, tuple(points))
        # Return tuple of FaceData instances
        return tuple(faces)

# Warp a triangular region from source image to destination image using affine transform
def warp_triangle(img_src, img_dst, tri_src, tri_dst):
    # Get bounding rectangles for source and destination triangles
    r1 = cv2.boundingRect(np.float32([tri_src]))
    r2 = cv2.boundingRect(np.float32([tri_dst]))
    
    # Offset triangle coordinates relative to bounding rectangles
    tri1_cropped = [(p[0] - r1[0], p[1] - r1[1]) for p in tri_src]
    tri2_cropped = [(p[0] - r2[0], p[1] - r2[1]) for p in tri_dst]
    
    # Crop source image to bounding rectangle of source triangle
    img1_cropped = img_src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    # If cropped image is empty, return destination unchanged
    if img1_cropped.size == 0:
        return img_dst
    
    # Calculate affine transform matrix to map source triangle to destination triangle
    warp_mat = cv2.getAffineTransform(np.float32(tri1_cropped), np.float32(tri2_cropped))
    # Warp source triangle region to destination shape
    img2_cropped = cv2.warpAffine(img1_cropped, warp_mat, (r2[2], r2[3]), None,
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    # Create mask for destination triangle area with float32 type for blending
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)  # Compatibility with float images
    cv2.fillConvexPoly(mask, np.int32(tri2_cropped), (1.0, 1.0, 1.0), 16, 0)
    
    # Extract corresponding area from destination image for blending
    dst_slice = img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]]
    # Ensure destination slice and mask dimensions match to avoid errors
    if dst_slice.shape[:2] != mask.shape[:2]:
        print(f"Dimension mismatch: dst_slice {dst_slice.shape}, mask {mask.shape}")
        return img_dst
    
    # Blend warped source triangle into destination image using mask
    img_dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        dst_slice * (1.0 - mask) + img2_cropped * mask
    return img_dst

# Main function performing expression transfer from source to target image
def expression_transfer(source_img_path: str, target_img_path: str, output_path_with_dots: str, output_path_clean: str):
    backend = OptimizedFaceXFormerBackend()
    
    try:
        # Open source and target images in RGB mode
        source_img = Image.open(source_img_path).convert("RGB")
        target_img = Image.open(target_img_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Detect faces and landmarks in source and target images
    source_faces = backend.detect(source_img)
    target_faces = backend.detect(target_img)
    
    # Check if at least one face detected in both images
    if not source_faces or not target_faces:
        print("Expression transfer failed: No face detected in one or both images")
        return
    
    # Convert landmark points to numpy arrays for processing
    source_points = np.array(source_faces[0].points, dtype=np.float32)
    target_points = np.array(target_faces[0].points, dtype=np.float32)
    
    # Convert PIL images to numpy arrays with float32 type for accurate blending
    source_img_np = np.array(source_img, dtype=np.float32)  # Convert source image
    target_img_np = np.array(target_img, dtype=np.float32)  # Convert target image
    
    # Compute Delaunay triangulation on source points for mesh triangles
    tri = Delaunay(source_points)
    
    # For each triangle, warp from source to corresponding triangle in target
    for simplex in tri.simplices:
        tri_src = source_points[simplex]
        tri_dst = target_points[simplex]
        # Perform warping and blending of triangular region
        target_img_np = warp_triangle(source_img_np, target_img_np, tri_src, tri_dst)
    
    # Convert the processed numpy array back to uint8 PIL Image for saving
    clean_img = Image.fromarray(target_img_np.astype(np.uint8))  
    
    # Create a copy with red dots marking landmarks for visualization
    img_with_dots = Image.fromarray(target_img_np.copy().astype(np.uint8))
    draw = ImageDraw.Draw(img_with_dots)
    # Draw small red ellipses around each landmark point
    for x, y in target_points:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    try:
        # Save the clean image and the annotated image to disk
        clean_img.save(output_path_clean)
        img_with_dots.save(output_path_with_dots)
        print(f"Clean output saved to {output_path_clean}")
        print(f"Output with dots saved to {output_path_with_dots}")
    except Exception as e:
        print(f"Error saving output images: {e}")

# Run expression transfer if this script is executed directly
if __name__ == "__main__":
    source_img_path = "source.jpg"
    target_img_path = "target.jpg"
    output_path_with_dots = "output_expression_transfer_with_dots.jpg"
    output_path_clean = "output_expression_transfer_clean.jpg"
    expression_transfer(source_img_path, target_img_path, output_path_with_dots, output_path_clean)
