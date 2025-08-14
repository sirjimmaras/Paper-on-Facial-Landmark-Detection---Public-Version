import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(10, 6))
# Transformer layers
plt.text(0.3, 0.8, 'Multi-Head\nSelf-Attention', ha='center', va='center', bbox=dict(facecolor='lightblue'))
plt.text(0.3, 0.6, 'Feed-Forward\nNetwork', ha='center', va='center', bbox=dict(facecolor='lightgreen'))
plt.text(0.3, 0.4, 'Layer Norm\n& Residual', ha='center', va='center', bbox=dict(facecolor='lightyellow'))
plt.arrow(0.3, 0.7, 0, -0.1, head_width=0.05, head_length=0.05, fc='black', ec='black')
plt.arrow(0.3, 0.5, 0, -0.1, head_width=0.05, head_length=0.05, fc='black', ec='black')
# Facial region focus
plt.text(0.7, 0.7, 'Attention on\nEyes & Mouth', ha='center', va='center', bbox=dict(facecolor='lightcoral'))
plt.scatter([0.7, 0.7], [0.6, 0.5], c='red', s=100, label='Facial Regions')
plt.plot([0.3, 0.7], [0.4, 0.6], 'k--', label='Attention Flow')
plt.xlabel("Network Layers")
plt.ylabel("Attention Focus")
plt.legend(loc='lower center')  # Moved legend to bottom center
plt.axis('off')
plt.savefig('figure7_facexformer_transformer.jpg', dpi=300, bbox_inches='tight')
plt.close()
print("Figure generated: figure7_facexformer_transformer.jpg")