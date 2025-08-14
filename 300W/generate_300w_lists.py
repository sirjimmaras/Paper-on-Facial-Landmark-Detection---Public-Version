import os
import glob
import xml.etree.ElementTree as ET

def parse_xml_bboxes(xml_path):
    # Parse the XML file containing bounding box annotations
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bboxes = {}
    # Iterate over each <image> element in the XML
    for image in root.findall('.//image'):
        # Get image filename from 'file' attribute
        file_name = image.get('file')
        # Find the first <box> element inside this <image>
        box = image.find('.//box')
        if box is not None:
            # Extract box coordinates and size, convert to integers
            left = int(float(box.get('left')))
            top = int(float(box.get('top')))
            width = int(float(box.get('width')))
            height = int(float(box.get('height')))
            # Store bbox as [x1, y1, x2, y2] with absolute coordinates
            bboxes[file_name] = [left, top, left + width, top + height]
    return bboxes

def create_300w_lists(data_root, output_dir):
    # Create output directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Define dataset subsets and their corresponding folders within data_root
    subsets = {
        'train': ['afw', 'helen/trainset', 'lfpw/trainset'],
        'test_common': ['helen/testset', 'lfpw/testset'],
        'test_challenging': ['ibug'],
        'test_full': ['helen/testset', 'lfpw/testset', 'ibug']
    }
    
    # Parse bounding box annotations from XML files for train and test sets
    train_bboxes = parse_xml_bboxes(os.path.join(data_root, 'labels_ibug_300W_train.xml'))
    test_bboxes = parse_xml_bboxes(os.path.join(data_root, 'labels_ibug_300W_test.xml'))
    
    # Initialize dictionary to hold lists of entries for each subset
    lists = {key: [] for key in subsets}
    
    # Iterate over each subset and corresponding folders
    for subset, folders in subsets.items():
        for folder in folders:
            img_dir = os.path.join(data_root, folder)
            # Iterate over all JPEG images in the folder
            for img_path in glob.glob(os.path.join(img_dir, '*.jpg')):
                # Compute relative image path with respect to data_root
                rel_path = os.path.relpath(img_path, data_root)
                base_name = os.path.basename(img_path).replace('.jpg', '')
                # Corresponding .pts file path assumed to be in same folder with same basename
                pts_path = os.path.join(img_dir, base_name + '.pts')
                # Skip if corresponding .pts file does not exist
                if not os.path.exists(pts_path):
                    continue
                # Choose bounding box dictionary based on whether subset is train or test
                bbox = train_bboxes.get(rel_path, [0, 0, 0, 0]) if 'train' in subset else test_bboxes.get(rel_path, [0, 0, 0, 0])
                # Skip entries with zero bounding box (invalid or missing)
                if bbox == [0, 0, 0, 0]:
                    continue
                # Append entry string to the corresponding subset list:
                # format: "<img_path> <pts_path> <x1> <y1> <x2> <y2>"
                lists[subset].append(f"{img_path} {pts_path} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
        
        # Write the list entries for current subset to a .lst file in output_dir
        list_path = os.path.join(output_dir, f'300W_{subset}.lst')
        with open(list_path, 'w') as f:
            f.writelines(lists[subset])
        print(f"Saved {len(lists[subset])} entries to {list_path}")

if __name__ == "__main__":
    # Set root directory for 300W dataset and output directory for generated lists
    data_root = "~/2024/Facial_Landmark_Detection_Paper/300W/300W"
    output_dir = "~/2024/Facial_Landmark_Detection_Paper/300W/lists"
    # Expand user (~) and create lists
    create_300w_lists(os.path.expanduser(data_root), os.path.expanduser(output_dir))
