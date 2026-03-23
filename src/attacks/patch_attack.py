import os
import random
from PIL import Image
import numpy as np
import multiprocessing as mp
from shapely.geometry import Polygon
from PIL import Image
import numpy as np
import cv2 
import math 
import logging
from pathlib import Path

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create a file handler and set the logging level to INFO
file_handler = logging.FileHandler('logger.log')
file_handler.setLevel(logging.INFO)

# Create a console handler and set the logging level to ERROR
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.ERROR)

# Create a formatter and add it to the handlers
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

# Add the handlers to the logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Function that sets a global random seed
def set_global_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)   



def generate_random_noise_image(width, height):
    """
    Generate a random noise image.

    Args:
        width (int): Width of the image.
        height (int): Height of the image.

    Returns:
        Image: An image filled with random noise.
    """
    # Generate random noise array
    random_data = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    # Convert the noise array to an image
    noise_image = Image.fromarray(random_data)
    return noise_image

def generate_random_shape_with_noise(region_size):
    """
    Generate an image with a random shape (square, rectangle, triangle, ellipse, circle)
    filled with random noise within a given square region size on a transparent background using OpenCV.
    
    Args:
        region_size (int): The width and height of the square region.
    
    Returns:
        numpy.ndarray: An image array of the specified size with a randomly drawn shape filled with noise, on a transparent background.
    """
    logger.info(f"Generating random shape with noise in a {region_size}x{region_size} region")

    # Create an empty image with 4 channels (RGBA) with a transparent background
    image = np.zeros((region_size, region_size, 4), dtype=np.uint8)
    # Generate random noise
    random_data = np.random.randint(0, 256, (region_size, region_size, 3), dtype=np.uint8)
   
    # Choose a random shape type
    shape_type = random.choice(['square', 'rectangle', 'triangle', 'ellipse', 'circle'])
   
    if shape_type == 'square':
        side = region_size
        top_left = (0, 0)
        bottom_right = (side - 1, side - 1)
        cv2.rectangle(image, top_left, bottom_right, (255, 255, 255, 255), thickness=cv2.FILLED)
        logger.info(f"Generated random shape with noise: {shape_type} with side length {side}")

    elif shape_type == 'rectangle':
        # Determine orientation: parallel to x-axis or y-axis
        orientation = random.choice(['horizontal', 'vertical'])
        
        if orientation == 'horizontal':
            rect_width = region_size
            rect_height = random.randint(region_size // 2, region_size)
            top_left = (0, random.randint(0, region_size - rect_height))
            bottom_right = (rect_width - 1, top_left[1] + rect_height - 1)
        else:  # vertical
            rect_height = region_size
            rect_width = random.randint(region_size // 2, region_size)
            top_left = (random.randint(0, region_size - rect_width), 0)
            bottom_right = (top_left[0] + rect_width - 1, rect_height - 1)
        
        cv2.rectangle(image, top_left, bottom_right, (255, 255, 255, 255), thickness=cv2.FILLED)
        logger.info(f"Generated random shape with noise: {shape_type} with width {rect_width} and height {rect_height}")

    elif shape_type == 'triangle':
        # Define the side length of the equilateral triangle
        side_length = random.uniform(0.5 * region_size, region_size)
        
        # Calculate the height of the equilateral triangle
        height = (math.sqrt(3) / 2) * side_length

        # Choose a random edge to place the first vertex
        edge = random.choice(['top', 'right', 'bottom', 'left'])

        if edge == 'top':
            point1 = (random.randint(0, region_size - int(side_length)), 0)
            point2 = (point1[0] + int(side_length), 0)
            point3 = (point1[0] + int(side_length / 2), int(height))
        elif edge == 'right':
            point1 = (region_size, random.randint(0, region_size - int(height)))
            point2 = (region_size, point1[1] + int(height))
            point3 = (region_size - int(side_length), point1[1] + int(height / 2))
        elif edge == 'bottom':
            point1 = (random.randint(0, region_size - int(side_length)), region_size)
            point2 = (point1[0] + int(side_length), region_size)
            point3 = (point1[0] + int(side_length / 2), region_size - int(height))
        elif edge == 'left':
            point1 = (0, random.randint(0, region_size - int(height)))
            point2 = (0, point1[1] + int(height))
            point3 = (int(side_length), point1[1] + int(height / 2))

        points = np.array([point1, point2, point3])
        cv2.fillPoly(image, [points], (255, 255, 255, 255))
        logger.info(f"Generated random shape with noise: {shape_type} with side length {side_length} and height {height}")

    elif shape_type == 'ellipse' or shape_type == 'circle':
        center = (region_size // 2, region_size // 2)
        if shape_type == 'circle':
            radius = region_size // 2
            cv2.circle(image, center, radius, (255, 255, 255, 255), thickness=cv2.FILLED)
            logger.info(f"Generated random shape with noise: {shape_type} with radius {radius} at center {center}")
            
        else:
            axes = (region_size // 2, random.randint(region_size // 4, region_size // 2))
            angle = 0
            startAngle = 0
            endAngle = 360
            cv2.ellipse(image, center, axes, angle, startAngle, endAngle, (255, 255, 255, 255), thickness=cv2.FILLED)
            logger.info(f"Generated random shape with noise: {shape_type} with axes {axes[0] } and {axes[1]}  at center {center}")
   
    # Apply the random noise only where the image is not transparent (where there is a shape)
    alpha_channel = image[:, :, 3]  # Alpha channel used as a mask
    for i in range(3):  # Apply to R, G, B channels
        image[:, :, i] = np.where(alpha_channel == 255, random_data[:, :, i], 0)
   
    return image

def read_bbox_annotations(annotation_path, bbox_format="xyxyxyxy"):
    from ..bbox_utils import read_annotations
    return read_annotations(annotation_path, bbox_format)

def calculate_significant_overlap(bbox1, bbox2, threshold=0.75):
    """
    Determine if bbox1 is significantly within bbox2.
    
    Args:
        bbox1, bbox2 (List[float]): Coordinates of the bounding boxes, where the first element is the class.
        threshold (float): Threshold to consider bbox as inside another (default 75%).

    Returns:
        bool: True if bbox1 is within bbox2 above the threshold percentage.
    """
    from ..bbox_utils import calculate_bbox_overlap
    
    # Extract coordinates (skip class_id at index 0)
    coords1 = bbox1[1:]
    coords2 = bbox2[1:]
    
    return calculate_bbox_overlap(coords1, coords2, threshold)

def process_annotations_parts(parent_annotations, child_annotations, threshold=0.75):
    """
    Process the parent and child annotations to identify significant overlaps between bounding boxes.
    
    Args:
        parent_annotations (List): List of parent bounding box annotations.
        child_annotations (List): List of child bounding box annotations.
        threshold (float): Threshold to consider the overlap significant (default 0.75).
        
    Returns:
        Tuple: A tuple containing lists of parent and child annotations with significant overlaps.
    """

    relations = []
    for i, parent_bbox in enumerate(parent_annotations):
        children = []
        for j, child_bbox in enumerate(child_annotations):
            if calculate_significant_overlap(parent_bbox, child_bbox, threshold):
                children.append(child_bbox) 
                logger.debug(f"Found significant overlap between parent {parent_bbox} and child {child_bbox}")
        relations.append((parent_bbox, children))
    return relations


def select_random_numpy_image(numpy_overlay_images_folder):
    npy_files = [f for f in os.listdir(numpy_overlay_images_folder) if f.endswith('.npy')]
    if not npy_files:
        return None
    random_file = random.choice(npy_files)
    npy_path = os.path.join(numpy_overlay_images_folder, random_file)
    numpy_image = np.load(npy_path)
    return numpy_image

def select_random_image(folder_path):
    images = [img for img in os.listdir(folder_path) if img.endswith(('.png', '.jpg', '.jpeg', ".tif", "bmp"))]
    if not images:
        return None
    return os.path.join(folder_path, random.choice(images))

def select_random_elements(input_list, selection_rate):
    """
    Select a ceiling number of elements from the input list based on the selection rate.

    Args:
        input_list (list): The list of elements to select from.
        selection_rate (float): The rate at which to select elements (0 to 1).

    Returns:
        list: A list of selected elements.
    """
    if not 0 <= selection_rate <= 1:
        raise ValueError("Selection rate must be between 0 and 1")
    
    num_elements_to_select = math.ceil(len(input_list) * selection_rate)
    
    return random.sample(input_list, num_elements_to_select)

def calculate_distance(p1, p2):
    return np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)

def calculate_midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)

def calculate_overlay_size(points, base_img_size, scaling):
    w, h = base_img_size
    distances = [calculate_distance(points[i], points[(i + 1) % 4]) for i in range(4)]
    shortest_indices = np.argsort(distances)[:2]
    shortest_distance = min(distances[shortest_indices[0]], distances[shortest_indices[1]])
    midpoints = [calculate_midpoint(points[shortest_indices[i]], points[(shortest_indices[i] + 1) % 4]) for i in range(2)]
    overlay_size = int(max(shortest_distance * min(w, h) * scaling, 1.0))
    return overlay_size, midpoints

def resize_overlay_image(overlay_img_array, overlay_size):
    overlay_img = Image.fromarray(overlay_img_array, 'RGB')
    overlay_img_resized = overlay_img.resize((overlay_size, overlay_size))
    mask = overlay_img_resized.split()[3] if overlay_img_resized.mode == 'RGBA' else None
    return overlay_img_resized, mask

import logging

def superimpose_overlay(base_img, overlay_img_resized, mask, positions, base_img_size, overlay_size):
    logging.info("Starting to superimpose overlay onto base image")
    w, h = base_img_size
    for i, position in enumerate(positions):
        logging.debug(f"Processing position {i+1} of {len(positions)}")
        left = int(position[0] * w - overlay_size / 2)
        upper = int(position[1] * h - overlay_size / 2)
        right = left + overlay_size
        lower = upper + overlay_size
        overlay_position = (left, upper, right, lower)
        if mask is None:
            logging.debug("No mask provided, pasting overlay without transparency")
            base_img.paste(overlay_img_resized, overlay_position)
        else:
            logging.debug("Mask provided, applying transparency")
            mask = mask.convert('L')
            mask = mask.resize(overlay_img_resized.size)
            base_img.paste(overlay_img_resized, overlay_position, mask)
    logging.info("Finished superimposing overlay onto base image")
    return base_img

def calculate_corners(points):
    return points.tolist()  # Convert numpy array to list

def calculate_center(points):
    center_x = np.mean(points[:, 0])
    center_y = np.mean(points[:, 1])
    return [center_x, center_y]

def superimpose_image_with_numpy_overlay(base_img, points, configs=['midpoints'], scalings=[1]):
    logger.info(f"Superimposing image with numpy overlay: points={points}, configs={configs}, scalings={scalings}")
    points_array = np.array(points).reshape(4, 2)
    base_img_size = base_img.size

    # Ensure configs and scalings lists are of the same length
    if len(configs) != len(scalings):
        raise ValueError("The length of configs and scalings lists must be the same.")

    corners = calculate_corners(points_array)
    center = calculate_center(points_array)
    overlay_img_resized = None
    mask = None

    for config, scaling in zip(configs, scalings):
        overlay_size, midpoints = calculate_overlay_size(points_array, base_img_size, scaling)
        overlay_img_array = generate_random_shape_with_noise(overlay_size)
        overlay_img_resized = Image.fromarray(overlay_img_array, 'RGBA')  # Convert numpy array to PIL image
        mask = overlay_img_resized.split()[3] if overlay_img_resized.mode == 'RGBA' else None

        if config == 'midpoints':
            # Superimpose on midpoints
            base_img = superimpose_overlay(base_img, overlay_img_resized, mask, midpoints, base_img_size, overlay_size)

        elif config == 'corners':
            # Superimpose on corners
            base_img = superimpose_overlay(base_img, overlay_img_resized, mask, corners, base_img_size, overlay_size)

        elif config == 'center':
            # Superimpose on center
            base_img = superimpose_overlay(base_img, overlay_img_resized, mask, [center], base_img_size, overlay_size)

    return base_img

def process_object_patch_attack(base_img, annotations, class_configurations, scalings):
    """Apply patches directly to main objects (object attack mode)."""
    try:
        # Get all objects that have configurations
        target_objects = []
        for annotation in annotations:
            class_id = int(annotation[0])
            class_config = next((cfg for cfg in class_configurations if cfg["class_id"] == class_id), None)
            if class_config:
                target_objects.append((annotation, class_config))
        
        # Apply selection rate to each class separately
        for class_id in set(cfg["class_id"] for cfg in class_configurations):
            class_objects = [(ann, cfg) for ann, cfg in target_objects if int(ann[0]) == class_id]
            if not class_objects:
                continue
                
            class_config = class_objects[0][1]  # Get config (same for all objects of this class)
            num_to_select = math.ceil(len(class_objects) * class_config["selection_rate"])
            selected_objects = random.sample(class_objects, min(num_to_select, len(class_objects)))
            
            # Apply patches to selected objects
            for annotation, config in selected_objects:
                coords = np.array(annotation[1:]).reshape(-1, 2)
                base_img = superimpose_image_with_numpy_overlay(
                    base_img,
                    coords,
                    configs=config["configs"],
                    scalings=scalings
                )
                logger.debug(f"Applied object patch to class {annotation[0]} object")
        
        return base_img
        
    except Exception as e:
        logger.error(f"Error in object patch attack: {str(e)}")
        return base_img

def process_part_patch_attack(base_img, annotations, class_configurations, scalings, overlap_threshold, ignore_classes):
    """Apply patches to object parts using hierarchical parent-child relationships (part attack mode)."""
    try:
        # Identify parent objects (those with configurations)
        parent_class_ids = [cfg["class_id"] for cfg in class_configurations]
        parent_annotations = [ann for ann in annotations if int(ann[0]) in parent_class_ids]
        
        # Identify child objects (potential parts) - exclude parents and ignored classes
        child_annotations = [ann for ann in annotations 
                           if int(ann[0]) not in parent_class_ids 
                           and (not ignore_classes or int(ann[0]) not in ignore_classes)]
        
        if not parent_annotations or not child_annotations:
            logger.debug("No valid parent-child relationships found")
            return base_img
        
        # Find parent-child relationships using overlap detection
        relations = process_annotations_parts(parent_annotations, child_annotations, overlap_threshold)
        
        # Collect all parts with their parent configurations
        all_parts_with_configs = []
        for parent_bbox, children_bboxes in relations:
            parent_class_id = int(parent_bbox[0])
            parent_config = next((cfg for cfg in class_configurations if cfg["class_id"] == parent_class_id), None)
            if parent_config and children_bboxes:
                for child_bbox in children_bboxes:
                    all_parts_with_configs.append((child_bbox, parent_config))
        
        if not all_parts_with_configs:
            logger.debug("No parts found with valid parent configurations")
            return base_img
        
        # Apply selection rate globally across all parts for each parent class
        for parent_class_id in parent_class_ids:
            parent_config = next((cfg for cfg in class_configurations if cfg["class_id"] == parent_class_id), None)
            if not parent_config:
                continue
                
            # Get all parts belonging to this parent class
            class_parts = [(child, cfg) for child, cfg in all_parts_with_configs 
                          if cfg["class_id"] == parent_class_id]
            
            if not class_parts:
                continue
                
            # Randomly select parts based on selection rate (global selection)
            num_to_select = math.ceil(len(class_parts) * parent_config["selection_rate"])
            selected_parts = random.sample(class_parts, min(num_to_select, len(class_parts)))
            
            # Apply patches to selected parts using parent's configuration
            for child_bbox, config in selected_parts:
                coords = np.array(child_bbox[1:]).reshape(-1, 2)
                base_img = superimpose_image_with_numpy_overlay(
                    base_img,
                    coords,
                    configs=config["configs"],
                    scalings=scalings
                )
                logger.debug(f"Applied part patch to class {child_bbox[0]} part (parent class {config['class_id']})")
        
        return base_img
        
    except Exception as e:
        logger.error(f"Error in part patch attack: {str(e)}")
        return base_img

def process_single_image_patch(image_name, base_image_folder, annotation_folder, images_dir, 
                              class_configurations, extensions, ignore_classes, overlap_threshold, bbox_format):
    """Process a single image with patch overlays."""
    try:
        if not any(image_name.lower().endswith(ext) for ext in extensions):
            return None
            
        image_path = os.path.join(base_image_folder, image_name)
        base_img = Image.open(image_path)
        
        # Get corresponding annotation
        annotation_name = os.path.splitext(image_name)[0] + '.txt'
        annotation_path = os.path.join(annotation_folder, annotation_name)
    
        if not os.path.exists(annotation_path):
            logger.warning(f"No annotation found for {image_name}")
            return None

        # Read annotations
        annotations = read_bbox_annotations(annotation_path, bbox_format)
        
        # Process each annotation
        for annotation in annotations:
            class_id = int(annotation[0])
            
            # Skip ignored classes
            if ignore_classes and class_id in ignore_classes:
                continue
            
            # Get class configuration
            class_config = next((cfg for cfg in class_configurations if cfg["class_id"] == class_id), None)
            if not class_config:
                continue
            
            # Get coordinates
            coords = np.array(annotation[1:]).reshape(-1, 2)
            
            # Apply overlay
            base_img = superimpose_image_with_numpy_overlay(
                base_img,
                coords,
                configs=class_config["configs"],
                scalings=[overlap_threshold]
            )
    
        # Save processed image (keep original name for label matching)
        output_path = os.path.join(images_dir, image_name)
        base_img.save(output_path)
        logger.info(f"Saved processed image: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error processing image {image_name}: {str(e)}")
        return None

def process_single_image_object_patch(image_name, base_image_folder, annotation_folder, images_dir,
                                    class_configurations, extensions, scalings, bbox_format):
    """Process a single image with object patch attack."""
    try:
        if not any(image_name.lower().endswith(ext) for ext in extensions):
            return None
            
        image_path = os.path.join(base_image_folder, image_name)
        base_img = Image.open(image_path)
        
        # Get corresponding annotation
        annotation_name = os.path.splitext(image_name)[0] + '.txt'
        annotation_path = os.path.join(annotation_folder, annotation_name)
    
        if not os.path.exists(annotation_path):
            logger.warning(f"No annotation found for {image_name}")
            return None

        # Read annotations
        annotations = read_bbox_annotations(annotation_path, bbox_format)
        
        # Apply object patch attack
        base_img = process_object_patch_attack(base_img, annotations, class_configurations, scalings)
    
        # Save processed image (keep original name for label matching)
        output_path = os.path.join(images_dir, image_name)
        base_img.save(output_path)
        logger.info(f"Saved object patch processed image: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error processing image {image_name} for object patch: {str(e)}")
        return None

def process_single_image_part_patch(image_name, base_image_folder, annotation_folder, images_dir,
                                  class_configurations, extensions, scalings, overlap_threshold, ignore_classes, bbox_format):
    """Process a single image with part patch attack."""
    try:
        if not any(image_name.lower().endswith(ext) for ext in extensions):
            return None
            
        image_path = os.path.join(base_image_folder, image_name)
        base_img = Image.open(image_path)
        
        # Get corresponding annotation
        annotation_name = os.path.splitext(image_name)[0] + '.txt'
        annotation_path = os.path.join(annotation_folder, annotation_name)
    
        if not os.path.exists(annotation_path):
            logger.warning(f"No annotation found for {image_name}")
            return None

        # Read annotations
        annotations = read_bbox_annotations(annotation_path, bbox_format)
        
        # Apply part patch attack
        base_img = process_part_patch_attack(base_img, annotations, class_configurations, scalings, overlap_threshold, ignore_classes)
    
        # Save processed image (keep original name for label matching)
        output_path = os.path.join(images_dir, image_name)
        base_img.save(output_path)
        logger.info(f"Saved part patch processed image: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Error processing image {image_name} for part patch: {str(e)}")
        return None

def process_images_with_object_patches(
    base_image_folder,
    annotation_folder,
    images_dir,
    data_dir,
    class_configurations,
    extensions,
    num_threads=1,
    scalings=[0.5],
    seed_value=42,
    bbox_format="xyxyxyxy"
):
    """
    Process images with object patch attack.
    """
    try:
        # Set random seed
        set_global_seed(seed_value)

        # Get list of image files
        image_files = [f for f in os.listdir(base_image_folder) 
                      if any(f.lower().endswith(ext) for ext in extensions)]
        
        logger.info(f"Processing {len(image_files)} images with object patch attack using {num_threads} processes")
        
        # Process images with multiprocessing
        if num_threads > 1 and len(image_files) > 1:
            # Prepare arguments for multiprocessing
            process_args = [
                (image_name, base_image_folder, annotation_folder, images_dir,
                 class_configurations, extensions, scalings, bbox_format)
                for image_name in image_files
            ]
            
            with mp.Pool(processes=num_threads) as pool:
                results = pool.starmap(process_single_image_object_patch, process_args)
                
            # Log results
            successful = sum(1 for r in results if r is not None)
            logger.info(f"Successfully processed {successful}/{len(image_files)} images with object patches")
        else:
            # Sequential processing for single process or single image
            for image_name in image_files:
                process_single_image_object_patch(
                    image_name, base_image_folder, annotation_folder, images_dir,
                    class_configurations, extensions, scalings, bbox_format
                )
    
        return images_dir

    except Exception as e:
        logger.error(f"Error in process_images_with_object_patches: {str(e)}")
        raise

def process_images_with_part_patches(
    base_image_folder,
    annotation_folder,
    images_dir,
    data_dir,
    class_configurations,
    extensions,
    num_threads=1,
    scalings=[0.5],
    overlap_threshold=0.75,
    ignore_classes=None,
    seed_value=42,
    bbox_format="xyxyxyxy"
):
    """
    Process images with part patch attack.
    """
    try:
        # Set random seed
        set_global_seed(seed_value)

        # Get list of image files
        image_files = [f for f in os.listdir(base_image_folder) 
                      if any(f.lower().endswith(ext) for ext in extensions)]
        
        logger.info(f"Processing {len(image_files)} images with part patch attack using {num_threads} processes")
        
        # Process images with multiprocessing
        if num_threads > 1 and len(image_files) > 1:
            # Prepare arguments for multiprocessing
            process_args = [
                (image_name, base_image_folder, annotation_folder, images_dir,
                 class_configurations, extensions, scalings, overlap_threshold, ignore_classes, bbox_format)
                for image_name in image_files
            ]
            
            with mp.Pool(processes=num_threads) as pool:
                results = pool.starmap(process_single_image_part_patch, process_args)
                
            # Log results
            successful = sum(1 for r in results if r is not None)
            logger.info(f"Successfully processed {successful}/{len(image_files)} images with part patches")
        else:
            # Sequential processing for single process or single image
            for image_name in image_files:
                process_single_image_part_patch(
                    image_name, base_image_folder, annotation_folder, images_dir,
                    class_configurations, extensions, scalings, overlap_threshold, ignore_classes, bbox_format
                )
    
        return images_dir

    except Exception as e:
        logger.error(f"Error in process_images_with_part_patches: {str(e)}")
        raise

def process_images_with_dynamic_overlays(
    base_image_folder,
    annotation_folder,
    images_dir,
    data_dir,
    class_configurations,
    extensions,
    num_threads=1,
    ignore_classes=None,
    overlap_threshold=0.5,
    seed_value=42,
    bbox_format="xyxyxyxy"
):
    """
    Process images with dynamic overlays based on class configurations.
    """
    try:
        # Set random seed
        set_global_seed(seed_value)

        # Get directories from target_folder
        patches_dir = data_dir
        images_dir = images_dir

        # Get list of image files
        image_files = [f for f in os.listdir(base_image_folder) 
                      if any(f.lower().endswith(ext) for ext in extensions)]
        
        logger.info(f"Processing {len(image_files)} images with {num_threads} processes")
        
        # Process images with multiprocessing
        if num_threads > 1 and len(image_files) > 1:
            # Prepare arguments for multiprocessing
            process_args = [
                (image_name, base_image_folder, annotation_folder, images_dir,
                 class_configurations, extensions, ignore_classes, overlap_threshold, bbox_format)
                for image_name in image_files
            ]
            
            with mp.Pool(processes=num_threads) as pool:
                results = pool.starmap(process_single_image_patch, process_args)
                
            # Log results
            successful = sum(1 for r in results if r is not None)
            logger.info(f"Successfully processed {successful}/{len(image_files)} images")
        else:
            # Sequential processing for single process or single image
            for image_name in image_files:
                process_single_image_patch(
                    image_name, base_image_folder, annotation_folder, images_dir,
                    class_configurations, extensions, ignore_classes, overlap_threshold, bbox_format
                )
    
        return images_dir

    except Exception as e:
        logger.error(f"Error in process_images_with_dynamic_overlays: {str(e)}")
        raise
