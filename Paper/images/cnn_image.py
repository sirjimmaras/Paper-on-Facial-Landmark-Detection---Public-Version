import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.text(0.2, 0.8, 'Input (224x224x3)', ha='center', va='center', bbox=dict(facecolor='lightgray'))
plt.text(0.4, 0.8, 'Conv (32, 3x3)\nPool', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0.6, 0.8, 'Conv (64, 3x3)\nPool', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0.8, 0.8, 'FC Layers\nRegression (68x2)', ha='center', va='center', bbox=dict(facecolor='lightgreen'))
plt.arrow(0.3, 0.8, 0.1, 0, head_width=0.05, head_length=0.05, fc='black', ec='black')
plt.arrow(0.5, 0.8, 0.1, 0, head_width=0.05, head_length=0.05, fc='black', ec='black')
plt.arrow(0.7, 0.8, 0.1, 0, head_width=0.05, head_length=0.05, fc='black', ec='black')
plt.axis('off')
plt.savefig('figure5_cnn_architecture.jpg', dpi=300, bbox_inches='tight')
plt.close()
print("Figure generated: figure5_cnn_architecture.jpg")