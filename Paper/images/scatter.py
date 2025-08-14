import matplotlib.pyplot as plt

data = {
    'Dlib': {'nme': [6.5], 'fps': [50]},  
    'OpenFace': {'nme': [5.5], 'fps': [12]}, 
    'FAN': {'nme': [4.0], 'fps': [8]},  
    'FaceXFormer': {'nme': [3.5], 'fps': [12]}, 
    'Mediapipe': {'nme': [3.0], 'fps': [35]}
}

# Convert to lists for plotting 
nme_values = [sum(d['nme']) / len(d['nme']) if d['nme'] else 0 for d in data.values()]
fps_values = [sum(d['fps']) / len(d['fps']) if d['fps'] else 0 for d in data.values()]
methods = list(data.keys())

# Create scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(fps_values, nme_values, s=100)

# Annotate points
for i, method in enumerate(methods):
    plt.annotate(method, (fps_values[i], nme_values[i]), xytext=(5, 5), textcoords='offset points')

# Customize plot
plt.xlabel('Frames Per Second (FPS)', fontsize=10)
plt.ylabel('Normalized Mean Error (NME) (%)', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)
plt.axvline(30, color='r', linestyle='--', label='Real-Time Threshold (30 FPS)')
plt.legend()

# Adjust layout
plt.tight_layout()

# Save figure
plt.savefig('figure12_nme_vs_fps.jpg', dpi=300, bbox_inches='tight')
plt.close()

print("Figure generated: figure12_nme_vs_fps.jpg")