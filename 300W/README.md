Runnign guide

1. Install Required Dependencies

pip install numpy pillow opencv-python dlib face-alignment mediapipe matplotlib scipy

2. Download the 300W Dataset

3. Generate Test Lists

Use generate_300w_lists.py to create .lst files for training and testing subsets.

4. Evaluate Backends

Use evaluate_300w.py to run the evaluation on the 300W dataset.