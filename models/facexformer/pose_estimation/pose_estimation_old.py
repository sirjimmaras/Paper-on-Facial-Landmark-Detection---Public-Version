import torch
import torch.nn as nn
import torchvision
import dlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Tuple
import cv2

class Rectangle:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
    
    @property
    def width(self): return self.right - self.left
    
    @property
    def height(self): return self.bottom - self.top

class FaceData:
    def __init__(self, rect=None, points=None):
        self.rect = rect
        self.points = points or ()

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim = 128
        self.num_heads = 4
        assert self.feature_dim % self.num_heads == 0, "num_heads must divide feature_dim."
        self.qkv_proj = nn.Linear(self.feature_dim, self.feature_dim * 3)
        self.out_proj = nn.Linear(self.feature_dim, self.feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / np.sqrt(C // self.num_heads)
        attn = torch.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)

class SimpleTransformer(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(self.feature_dim)
        self.attn = Attention()
        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim * 4),
            nn.GELU(),
            nn.Linear(self.feature_dim * 4, self.feature_dim)
        )

    def forward(self, tokens: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(tokens + self.attn(tokens))
        tokens = self.norm(tokens + self.mlp(tokens))
        features = self.norm(features + self.attn(features))
        return tokens, features

class FeatureDecoder(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        self.landmark_token = nn.Embedding(1, self.feature_dim)
        self.transformer = SimpleTransformer()
        self.landmark_head = nn.Linear(self.feature_dim, 68 * 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tokens = self.landmark_token.weight.unsqueeze(0).expand(features.size(0), -1, -1)
        tokens, _ = self.transformer(tokens, features)
        return self.landmark_head(tokens[:, 0, :]).squeeze(0)

class OptimizedFaceXFormer(nn.Module):
    feature_dim = 128

    class FeatureMapNormalizer(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.proj = nn.Linear(input_dim, OptimizedFaceXFormer.feature_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.proj(x.unsqueeze(1))
            return x

    def __init__(self):
        super().__init__()
        try:
            mobilenet = torchvision.models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        except Exception as e:
            print(f"Error loading MobileNetV3 weights: {e}")
            raise
        self.backbone = nn.Sequential(*list(mobilenet.children())[:-1])
        self.normalizer = self.FeatureMapNormalizer(576)
        self.decoder = FeatureDecoder()

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        features = self.backbone(img)
        features = features.squeeze(-1).squeeze(-1)
        features = self.normalizer(features)
        return self.decoder(features)

class OptimizedFaceXFormerBackend:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        try:
            self.face_detector = dlib.get_frontal_face_detector()
        except Exception as e:
            print(f"Error initializing dlib face detector: {e}")
            raise
        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.model = OptimizedFaceXFormer().to(self.device)
        self.model.eval()
        if self.device == "cpu":
            try:
                self.model = torch.quantization.quantize_dynamic(self.model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
                print("Model quantized for CPU")
            except Exception as e:
                print(f"Error quantizing model: {e}")

    def detect(self, img: Image) -> Tuple[FaceData]:
        img_width, img_height = img.size
        try:
            img_np = np.array(img)
            rects = self.face_detector(img_np)
            print(f"Detected {len(rects)} faces")
        except Exception as e:
            print(f"Error in face detection: {e}")
            return tuple()
        faces = [FaceData()] * len(rects)
        for face_idx, rect in enumerate(rects):
            rect = Rectangle(rect.left(), rect.top(), rect.right(), rect.bottom())
            width_dilation, height_dilation = rect.width * 0.25, rect.height * 0.25
            rect.left = max(0, int(rect.left - width_dilation))
            rect.top = max(0, int(rect.top - height_dilation))
            rect.right = min(img_width, int(rect.right + width_dilation))
            rect.bottom = min(img_height, int(rect.bottom + height_dilation))
            cropped_img = img.crop((rect.left, rect.top, rect.right, rect.bottom))
            cropped_img = self.transform(cropped_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                try:
                    output = self.model(cropped_img)
                except Exception as e:
                    print(f"Error in model inference: {e}")
                    continue
            points = ((output.view(-1, 68, 2) + 1) * torch.tensor([rect.width, rect.height], device=self.device).view(1, 1, 2) - 1) / 2
            points = [(int(round(rect.left + p[0].item())), int(round(rect.top + p[1].item()))) for p in points[0]]
            faces[face_idx] = FaceData(rect, tuple(points))
        return tuple(faces)

def estimate_pose(points_2d: list) -> Tuple[float, float, float]:
    """
    Estimate head pose (yaw, pitch, roll) using 2D landmarks.
    Returns (yaw, pitch, roll) in degrees.
    """
    # Key landmarks (indices from FaceXFormer 68-point model)
    nose_tip = points_2d[30]       # Nose tip (landmark 30)
    chin = points_2d[8]            # Chin (landmark 8)
    left_eye = points_2d[36]       # Left eye outer corner (landmark 36)
    right_eye = points_2d[45]      # Right eye outer corner (landmark 45)
    left_mouth = points_2d[48]     # Left mouth corner (landmark 48)
    right_mouth = points_2d[54]    # Right mouth corner (landmark 54)

    # Simplified 3D face model (reference points for frontal face, in arbitrary units)
    model_points = np.array([
        [0.0, 0.0, 0.0],           # Nose tip
        [0.0, -330.0, -65.0],      # Chin
        [-225.0, 170.0, -135.0],   # Left eye outer
        [225.0, 170.0, -135.0],    # Right eye outer
        [-150.0, -150.0, -125.0],  # Left mouth corner
        [150.0, -150.0, -125.0]    # Right mouth corner
    ], dtype=np.float32)

    # Image points (2D projections)
    image_points = np.array([
        [nose_tip[0], nose_tip[1]],
        [chin[0], chin[1]],
        [left_eye[0], left_eye[1]],
        [right_eye[0], right_eye[1]],
        [left_mouth[0], left_mouth[1]],
        [right_mouth[0], right_mouth[1]]
    ], dtype=np.float32)

    # Camera parameters (approximation)
    img_width = 640  # Default width, adjust based on image
    focal_length = img_width  # Simplified focal length (approximated as image width)
    camera_matrix = np.array([
        [focal_length, 0, img_width / 2],
        [0, focal_length, img_width / 2],
        [0, 0, 1]
    ], dtype=np.float32)

    # Solve PnP to get rotation and translation
    dist_coeffs = np.zeros((4, 1))  # Assume no lens distortion
    success, rvec, tvec = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)

    if not success:
        print("Pose estimation failed")
        return 0.0, 0.0, 0.0

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)
    
    # Extract yaw, pitch, roll from rotation matrix
    yaw = np.arctan2(rmat[2, 0], rmat[2, 2]) * 180 / np.pi
    pitch = np.arctan2(-rmat[2, 1], np.sqrt(rmat[2, 0]**2 + rmat[2, 2]**2)) * 180 / np.pi
    roll = np.arctan2(rmat[1, 0], rmat[0, 0]) * 180 / np.pi

    return yaw, pitch, roll

def pose_estimation(img_path: str, output_path: str):
    backend = OptimizedFaceXFormerBackend()
    
    try:
        img = Image.open(img_path).convert("RGB")
    except FileNotFoundError as e:
        print(f"Error: Image not found - {e}")
        return
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    faces = backend.detect(img)
    
    if not faces:
        print("Pose estimation failed: No face detected")
        return
    
    points_2d = faces[0].points
    
    # Estimate pose
    yaw, pitch, roll = estimate_pose(points_2d)
    
    # Draw landmarks and pose annotations
    img_np = np.array(img)
    img_with_annotations = Image.fromarray(img_np.copy())
    draw = ImageDraw.Draw(img_with_annotations)
    
    # Draw red dots for landmarks
    for x, y in points_2d:
        draw.ellipse((x-2, y-2, x+2, y+2), fill="red")
    
    # Add pose annotations (text)
    try:
        font = ImageFont.truetype("arial.ttf", 20)  # Use default font if available
    except:
        font = ImageFont.load_default()  # Fallback to default PIL font
    draw.text((10, 10), f"Yaw: {yaw:.2f}°", fill="black", font=font)
    draw.text((10, 40), f"Pitch: {pitch:.2f}°", fill="black", font=font)
    draw.text((10, 70), f"Roll: {roll:.2f}°", fill="black", font=font)
    
    try:
        img_with_annotations.save(output_path)
        print(f"Output saved to {output_path}")
        print(f"Estimated Pose - Yaw: {yaw:.2f}°, Pitch: {pitch:.2f}°, Roll: {roll:.2f}°")
    except Exception as e:
        print(f"Error saving output image: {e}")

if __name__ == "__main__":
    img_path = "sample.jpg"
    output_path = "output_pose_estimation.jpg"
    pose_estimation(img_path, output_path)