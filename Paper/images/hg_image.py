import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(10, 6))
# Downsampling path
y = np.linspace(1, 0, 5)
x = np.zeros(5)
plt.plot(x, y, 'b-', label='Downsampling')
plt.text(0, 0.8, '128x128', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0, 0.6, '64x64', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0, 0.4, '32x16', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0, 0.2, '16x8', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0, 0.0, '8x4', ha='center', va='center', bbox=dict(facecolor='lightblue'))
# Upsampling path
x = np.ones(5)
plt.plot(x, y, 'r-', label='Upsampling')
plt.text(1, 0.0, '8x4', ha='center', va='center', bbox=dict(facecolor='lightpink'))
plt.text(1, 0.2, '16x8', ha='center', va='center', bbox=dict(facecolor='lightpink'))
plt.text(1, 0.4, '32x16', ha='center', va='center', bbox=dict(facecolor='lightpink'))
plt.text(1, 0.6, '64x64', ha='center', va='center', bbox=dict(facecolor='lightpink'))
plt.text(1, 0.8, '128x128', ha='center', va='center', bbox=dict(facecolor='lightpink'))
# Skip connections
plt.plot([0, 1], [0.8, 0.8], 'g--', label='Skip Connections')
plt.plot([0, 1], [0.6, 0.6], 'g--')
plt.plot([0, 1], [0.4, 0.4], 'g--')
plt.plot([0, 1], [0.2, 0.2], 'g--')
plt.xlabel('Network Path')
plt.ylabel('Resolution Scale')
plt.legend()
plt.axis('off')
plt.savefig('figure6_hourglass_structure.jpg', dpi=300, bbox_inches='tight')
plt.close()
print("Figure generated: figure6_hourglass_structure.jpg")