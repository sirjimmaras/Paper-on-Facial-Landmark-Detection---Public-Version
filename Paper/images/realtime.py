import matplotlib.pyplot as plt
import numpy as np

# Format: List of FPS values (single value or range for optimized models)
fps_values = {
    'Dlib': [50],
    'Mediapipe': [35],
    'FaceXFormer': [12],
    'Openface':[12],
    'FAN': [8], 
}

# Convert to list of mean FPS values for plotting (handle ranges by averaging)
fps_means = [np.mean(values) if values else 0 for values in fps_values.values()]
methods = list(fps_values.keys())

# Create bar plot
plt.figure(figsize=(10, 6))
bars = plt.bar(methods, fps_means, color=['blue'])

# Customize plot
plt.ylabel('Frames Per Second (FPS)', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save figure
plt.savefig('figure11_fps_barplot.jpg', dpi=300, bbox_inches='tight')
plt.close()

print("Figure generated: figure11_fps_barplot.jpg")