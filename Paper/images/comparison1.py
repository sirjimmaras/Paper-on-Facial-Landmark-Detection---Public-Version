import matplotlib.pyplot as plt
import numpy as np

# Format: List of NME values 
nme_dlib = [5.0, 6.0, 7.0]
nme_openface = [4.5, 5.5, 6.5]
nme_fan = [3.5, 4.0, 4.5]
nme_facexformer = [3.0, 3.5, 4.0]
nme_mediapipe = [2.5, 3.0, 3.5]

# Combine data into a list of lists
data = [nme_dlib, nme_openface, nme_fan, nme_facexformer, nme_mediapipe]

# Method labels
methods = ['Dlib', 'OpenFace', 'FAN', 'FaceXFormer', 'Mediapipe']

# Create box plot
plt.figure(figsize=(10, 6))
plt.boxplot(data, labels=methods, patch_artist=True)

# Customize plot
plt.xlabel('Methods', fontsize=10)
plt.ylabel('Normalized Mean Error (NME) (%)', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save figure
plt.savefig('figure8_nme_boxplot.jpg', dpi=300, bbox_inches='tight')
plt.close()

print("Figure generated: figure8_nme_boxplot.jpg")