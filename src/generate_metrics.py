# #!/usr/bin/env python
# # coding: utf-8



# import pandas as pd
# import numpy as np
# import json
# import yaml  # Added YAML import
# import os
# from pathlib import Path
# from shapely.geometry import Polygon
# from sklearn.metrics import average_precision_score
# import logging
# import tomli
# import glob
# import openpyxl

# # Create a logger
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)

# # Create a file handler and set the logging level to INFO
# file_handler = logging.FileHandler('logger.log')
# file_handler.setLevel(logging.INFO)

# # Create a console handler and set the logging level to ERROR
# console_handler = logging.StreamHandler()
# console_handler.setLevel(logging.ERROR)

# # Create a formatter and add it to the handlers
# formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# file_handler.setFormatter(formatter)
# console_handler.setFormatter(formatter)

# # Add the handlers to the logger
# logger.addHandler(file_handler)
# logger.addHandler(console_handler)
  

# def custom_sort_key(class_name, class_map):
#     return next((idx for idx, cl in enumerate(class_map.values()) if cl == class_name), float('inf'))

# def calculate_iou(rect1_coords, rect2_coords):
#     """Calculate IoU for bounding boxes (assumes xyxyxyxy format)."""
#     rect1 = Polygon([(rect1_coords[i], rect1_coords[i + 1]) for i in range(0, 8, 2)])
#     rect2 = Polygon([(rect2_coords[i], rect2_coords[i + 1]) for i in range(0, 8, 2)])
#     intersection = rect1.intersection(rect2).area
#     union = rect1.area + rect2.area - intersection
#     return intersection / union if union > 0 else 0.0

# # Parse a line from the prediction file
# def parse_line_pred(line, bbox_format="xyxyxyxy"):
#     from .bbox_utils import parse_annotation_line
#     return parse_annotation_line(line, bbox_format)

# # Parse a line from the ground truth file
# def parse_line_gt(line, bbox_format="xyxyxyxy"):
#     from .bbox_utils import parse_annotation_line
#     class_id, coords, _ = parse_annotation_line(line, bbox_format)
#     return class_id, coords, 1.0

# # Function to filter detections by class
# def filter_by_class(detections):
#     filtered = {}
#     for detection in detections:
#         class_id, coords, confidence = detection
#         if class_id not in filtered:
#             filtered[class_id] = []
#         filtered[class_id].append((coords, confidence))
#     return filtered

# def calculate_metrics_for_file(ground_truths, predictions):
#     """
#     Calculate metrics for a single file.
    
#     Args:
#         ground_truths (list): List of ground truth detections
#         predictions (list): List of predicted detections
        
#     Returns:
#         dict: Dictionary containing metrics for each class
#     """
#     if not ground_truths or not predictions:
#         return {}

#     tp = []
#     conf = []
#     pred_cls = []
#     target_cls = []

#     for gt in ground_truths:
#         target_cls.append(gt[0])

#     for pred in predictions:
#         pred_cls.append(pred[0])
#         conf.append(pred[2])
        
#         matched = False
#         for gt in ground_truths:
#             if gt[0] == pred[0] and calculate_iou(pred[1], gt[1]) >= 0.45:
#                 logging.info(f"Matched ground truth: {gt} with prediction: {pred}")
#                 logging.info(f"Box details: GT - {gt[1]}, Pred - {pred[1]}")
#                 tp.append(1)
#                 matched = True
#                 break
#         if not matched:
#             tp.append(0)

#     tp = np.array(tp).reshape(-1, 1)
#     conf = np.array(conf)
#     pred_cls = np.array(pred_cls)
#     target_cls = np.array(target_cls)

#     tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values = ap_per_class(
#         tp, conf, pred_cls, target_cls, plot=False, save_dir=Path('.'), names={})
#     logging.info(f"true positives: {tp} false positives: {fp} precision: {p} recall: {r} f1 score: {f1} ap: {ap} unique classes: {unique_classes}")
#     class_metrics = {}
#     for i, class_id in enumerate(unique_classes):
#         class_id_str = str(class_id)  # Ensure class_id is string
#         class_metrics[class_id_str] = {
#             'Precision': p[i],
#             'Recall': r[i],
#             'F1-score': f1[i],
#             'TP': tp[i],
#             'FP': fp[i],
#             'FN': len(target_cls[target_cls == class_id_str]) - tp[i],
#             'AP': ap[i].mean(),
#             'mAP50': ap[i].mean(),
#             'mAP50-95': 0.0,
#             'Instances': len(target_cls[target_cls == class_id_str]),
#             'confidence': conf[pred_cls == class_id_str].tolist()
#         }

#     return class_metrics

# def ap_per_class(tp, conf, pred_cls, target_cls, plot=False, save_dir=Path(), names=(), eps=1e-16, prefix=""):
#     i = np.argsort(-conf)
#     tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

#     unique_classes, nt = np.unique(target_cls, return_counts=True)
#     nc = unique_classes.shape[0]

#     x, prec_values = np.linspace(0, 1, 1000), []

#     ap, p_curve, r_curve = np.zeros((nc, tp.shape[1])), np.zeros((nc, 1000)), np.zeros((nc, 1000))
#     for ci, c in enumerate(unique_classes):
#         i = pred_cls == c
#         n_l = nt[ci]
#         n_p = i.sum()
#         if n_p == 0 or n_l == 0:
#             continue

#         fpc = (1 - tp[i]).cumsum(0)
#         tpc = tp[i].cumsum(0)

#         recall = tpc / (n_l + eps)
#         r_curve[ci] = np.interp(-x, -conf[i], recall[:, 0], left=0)

#         precision = tpc / (tpc + fpc)
#         p_curve[ci] = np.interp(-x, -conf[i], precision[:, 0], left=1)

#         for j in range(tp.shape[1]):
#             ap[ci, j], mpre, mrec = compute_ap(recall[:, j], precision[:, j])
#             if plot and j == 0:
#                 prec_values.append(np.interp(x, mrec, mpre))

#     prec_values = np.array(prec_values)

#     f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
#     names = [v for k, v in names.items() if k in unique_classes]
#     names = dict(enumerate(names))

#     i = smooth(f1_curve.mean(0), 0.1).argmax()
#     p, r, f1 = p_curve[:, i], r_curve[:, i], f1_curve[:, i]
#     tp = (r * nt).round()
#     fp = (tp / (p + eps) - tp).round()
#     return tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values
# def compute_ap(recall, precision):
#     mrec = np.concatenate(([0.0], recall, [1.0]))
#     mpre = np.concatenate(([1.0], precision, [0.0]))

#     mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

#     x = np.linspace(0, 1, 101)
#     ap = np.trapz(np.interp(x, mrec, mpre), x)

#     return ap, mpre, mrec

# def smooth(y, f=0.05):
#     nf = round(len(y) * f * 2) // 2 + 1
#     p = np.ones(nf // 2)
#     yp = np.concatenate((p * y[0], y, p * y[-1]))
#     return np.convolve(yp, np.ones(nf) / nf, mode='valid')

# def process_folder(gt_folder, pred_folder, iouthresh=0.5, bbox_format="xyxyxyxy"):
#     """
#     Process a folder of ground truth and prediction files to calculate metrics.
#     Only considers .txt files present in both folders.
#     """
#     gt_files = set([os.path.basename(f) for f in glob.glob(os.path.join(gt_folder, '*.txt'))])
#     pred_files = set([os.path.basename(f) for f in glob.glob(os.path.join(pred_folder, '*.txt'))])
#     matched_files = gt_files & pred_files

#     all_tp = []
#     all_conf = []
#     all_pred_cls = []
#     all_target_cls = []
#     class_counts = {}

#     # Initialize class_counts with all classes from ground truth
#     for file in matched_files:
#         file1_path = os.path.join(gt_folder, file)
#         try:
#             ground_truths = [parse_line_gt(line, bbox_format) for line in open(file1_path)]
#             for gt in ground_truths:
#                 class_id = gt[0]
#                 if class_id not in class_counts:
#                     class_counts[class_id] = 0
#                 class_counts[class_id] += 1
#         except Exception as e:
#             logger.error(f"Error processing ground truth file {file}: {e}")
#             continue

#     # Process predictions and calculate metrics
#     for file in matched_files:
#         file1_path = os.path.join(gt_folder, file)
#         file2_path = os.path.join(pred_folder, file)

#         try:
#             ground_truths = [parse_line_gt(line, bbox_format) for line in open(file1_path)]
#             predictions = [parse_line_pred(line, bbox_format) for line in open(file2_path)]
#         except Exception as e:
#             logger.error(f"Error processing {file}: {e}")
#             continue

#         for gt in ground_truths:
#             all_target_cls.append(gt[0])

#         for pred in predictions:
#             all_pred_cls.append(pred[0])
#             all_conf.append(pred[2])
#             matched = False
#             for gt in ground_truths:
#                 if str(gt[0]) == str(pred[0]) and calculate_iou(pred[1], gt[1]) >= iouthresh:
#                     all_tp.append(1)
#                     matched = True
#                     break
#             if not matched:
#                 all_tp.append(0)

#     # Initialize metrics for all classes, even if no predictions
#     all_class_metrics = {}
#     for class_id in class_counts.keys():
#         all_class_metrics[class_id] = {
#             'Precision': 0.0,
#             'Recall': 0.0,
#             'F1-score': 0.0,
#             'TP': 0,
#             'FP': 0,
#             'FN': class_counts[class_id],
#             'AP': 0.0,
#             'mAP50': 0.0,
#             'mAP50-95': 0.0,
#             'Instances': class_counts[class_id],
#             'confidence': []
#         }

#     if all_tp:  # Only calculate metrics if we have predictions
#         all_tp = np.array(all_tp).reshape(-1, 1)
#         all_conf = np.array(all_conf)
#         all_pred_cls = np.array(all_pred_cls)
#         all_target_cls = np.array(all_target_cls)

#         tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values = ap_per_class(
#             all_tp, all_conf, all_pred_cls, all_target_cls, plot=False, save_dir=Path('.'), names={})

#         for i, class_id in enumerate(unique_classes):
#             class_id_str = str(class_id)  # Ensure class_id is string
#             # Ensure the class exists in all_class_metrics (predictions might have classes not in ground truth)
#             if class_id_str not in all_class_metrics:
#                 all_class_metrics[class_id_str] = {
#                     'Precision': 0.0,
#                     'Recall': 0.0,
#                     'F1-score': 0.0,
#                     'TP': 0,
#                     'FP': 0,
#                     'FN': 0,  # No ground truth instances for this class
#                     'AP': 0.0,
#                     'mAP50': 0.0,
#                     'mAP50-95': 0.0,
#                     'Instances': 0,  # No ground truth instances
#                     'confidence': []
#                 }
            
#             # Get the count for this class (0 if not in ground truth)
#             class_count = class_counts.get(class_id_str, 0)
            
#             all_class_metrics[class_id_str].update({
#                 'Precision': p[i],
#                 'Recall': r[i],
#                 'F1-score': f1[i],
#                 'TP': int(tp[i]),
#                 'FP': int(fp[i]),
#                 'FN': int(class_count - tp[i]),
#                 'AP': ap[i].mean(),
#                 'mAP50': ap[i].mean(),
#                 'confidence': all_conf[all_pred_cls == class_id_str].tolist()
#             })

#     return all_class_metrics, class_counts

# def print_class_metrics(all_class_metrics, class_names, class_counts, classes_to_display):
#     """
#     Create a DataFrame with class metrics.
    
#     Args:
#         all_class_metrics (dict): Dictionary containing metrics for each class
#         class_names (dict): Mapping of class IDs to class names
#         class_counts (dict): Count of instances for each class
#         classes_to_display (list): List of class names to include
        
#     Returns:
#         pd.DataFrame: DataFrame containing the metrics
#     """
#     cols = ["Class", "Instances", "Precision", "Recall", "F1-score", "mAP50", "mAP50-95"]
#     df_rows = []
    
#     for class_id, metrics in all_class_metrics.items():
#         class_name = class_names.get(str(class_id))  # Convert class_id to string
#         if class_name in classes_to_display:
#             instances = metrics['Instances']
#             precision = metrics['Precision']
#             recall = metrics['Recall']
#             f1_score = metrics['F1-score']
#             map50 = metrics['mAP50']
#             map50_95 = metrics['mAP50-95']
            
#             # Ensure we have valid numeric values
#             precision = float(precision) if not np.isnan(precision) else 0.0
#             recall = float(recall) if not np.isnan(recall) else 0.0
#             f1_score = float(f1_score) if not np.isnan(f1_score) else 0.0
#             map50 = float(map50) if not np.isnan(map50) else 0.0
#             map50_95 = float(map50_95) if not np.isnan(map50_95) else 0.0
            
#             df_rows.append((
#                 class_name,
#                 instances,
#                 round(precision, 4),
#                 round(recall, 4),
#                 round(f1_score, 4),
#                 round(map50, 4),
#                 round(map50_95, 4)
#             ))
    
#     df = pd.DataFrame(df_rows, columns=cols)
#     logger.info(f"Created DataFrame with {len(df)} rows and columns: {df.columns.tolist()}")
#     return df

# def add_heading(df, heading):
#     """
#     Add a heading row to a DataFrame.
    
#     Args:
#         df (pd.DataFrame): The DataFrame to add the heading to
#         heading (str): The heading text to add
        
#     Returns:
#         pd.DataFrame: DataFrame with the heading added
#     """
#     # Create a new DataFrame with the heading
#     heading_df = pd.DataFrame([[heading] + [''] * (len(df.columns) - 1)], columns=df.columns)
#     # Concatenate the heading with the original DataFrame
#     return pd.concat([heading_df, df], ignore_index=True)

# def generate_individual_metrics(main_folder_name, model_details, experiment_name, xai_class_map, nonxai_class_map, classes_to_display, dest_dir=None, gt_dir=None, pred_dir=None, bbox_format="xyxyxyxy"):
#     """
#     Generate individual metrics for each model type (XAI and NONXAI).
#     """
#     # Extract attack type and value from experiment name
#     parts = experiment_name.split('_')
#     if len(parts) >= 3:
#         attack_type = parts[-2]  # Second to last part
#         attack_value = parts[-1]  # Last part
#     else:
#         attack_type = "unknown"
#         attack_value = "unknown"

#     experiments_to_run = ["XAI", "NONXAI"]
#     xai_output_files = []
#     nonxai_output_files = []
    
#     def create_metrics_file(output_dir, type_, class_map, idx=1):
#         """Helper function to create a metrics Excel file with default values"""
#         try:
#             # Create directory if it doesn't exist
#             os.makedirs(output_dir, exist_ok=True)
            
#             # Create DataFrame with default values
#             empty_df = pd.DataFrame(columns=["Class", "Instances", "Precision", "Recall", "F1-score", "mAP50", "mAP50-95"])
#             for class_name in classes_to_display:
#                 empty_df.loc[len(empty_df)] = [class_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0]
            
#             empty_df = empty_df.sort_values(by='Class', key=lambda x: x.apply(lambda y: custom_sort_key(y, class_map))).reset_index(drop=True)
            
#             # Create file path
#             file_path = os.path.join(output_dir, f"{type_}_{attack_type}_{attack_value}_{idx}.xlsx")
            
#             # Write to Excel
#             with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
#                 empty_df.to_excel(writer, index=False)
                
#             logger.info(f"Created metrics Excel file for {type_} at {file_path}")
#             return file_path
#         except Exception as e:
#             logger.error(f"Failed to create metrics Excel file for {type_}: {str(e)}")
#             return None
    
#     try:
#         for type_ in experiments_to_run:
#             class_map = xai_class_map if type_ == "XAI" else nonxai_class_map
#             output_files = []
            
#             if type_ not in model_details:
#                 logger.error(f"Model type {type_} not found in model_details")
#                 continue
            
#             # First collect all metrics
#             for idx, model in enumerate(model_details[type_], 1):
#                 # main_folder_name points to images dir, so go up one level to attack dir, then to data dir
#                 attack_dir = os.path.dirname(main_folder_name)
#                 output_dir = os.path.join(attack_dir, "data")
                
#                 pred_folder = model.get("pred_file", "NOT_SET")
#                 gt_folder = model.get("label_file", "NOT_SET")
                
#                 # Verify folders exist
#                 if not os.path.exists(pred_folder):
#                     logger.error(f"Prediction folder not found: {pred_folder}")
#                     continue
#                 if not os.path.exists(gt_folder):
#                     logger.error(f"Ground truth folder not found: {gt_folder}")
#                     continue

#                 # Calculate P and R at 0.45 IOU
#                 metrics_forpr, class_counts = process_folder(gt_folder, pred_folder, 0.45, bbox_format)
#                 if not metrics_forpr:
#                     logger.warning(f"No metrics generated for {type_} model {idx} at 0.45 IOU")
#                     continue

#                 # Calculate mAP50 at 0.50 IOU
#                 metrics_formap50, _ = process_folder(gt_folder, pred_folder, 0.50, bbox_format)
#                 if not metrics_formap50:
#                     logger.warning(f"No metrics generated for {type_} model {idx} at 0.50 IOU")
#                     continue

#                 # Copy mAP50
#                 for ele, ele50 in zip(metrics_forpr.values(), metrics_formap50.values()):
#                     ele['mAP50'] = ele50['mAP50']
#                     ele['mAP50-95'] = 0.0

#                 # Calculate mAP50-95
#                 metrics_formap_list = []
#                 for thresh in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
#                     metrics_formap_, _ = process_folder(gt_folder, pred_folder, thresh, bbox_format)
#                     if metrics_formap_:
#                         metrics_formap_list.append(metrics_formap_)

#                 if metrics_formap_list:
#                     # Adding mAP50-95 values
#                     for ele in metrics_formap_list:
#                         for i, j in zip(metrics_forpr.values(), ele.values()):
#                             i['mAP50-95'] = i['mAP50-95'] + j['mAP50']

#                     # Dividing by number of successful thresholds for average
#                     num_thresholds = len(metrics_formap_list)
#                     for ele in metrics_forpr.values():
#                         ele['mAP50-95'] = ele['mAP50-95'] / num_thresholds

#                 cur_df = print_class_metrics(metrics_forpr, class_map, class_counts, set(classes_to_display))
#                 if not cur_df.empty:
#                     cur_df = cur_df.sort_values(by='Class', key=lambda x: x.apply(lambda y: custom_sort_key(y, class_map))).reset_index(drop=True)
#                     file_path = os.path.join(output_dir, f"{type_}_{attack_type}_{attack_value}_{idx}.xlsx")
#                     os.makedirs(output_dir, exist_ok=True)
#                     with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
#                         cur_df.to_excel(writer, index=False)
#                     output_files.append(file_path)
#                     logger.info(f"Saved metrics for {type_} model {idx} to {file_path}")
            
#             # If no metrics were created, create a default file
#             if not output_files:
#                 logger.warning(f"No metrics were generated for {type_} models. Creating default metrics file.")
#                 # Create default output directory
#                 attack_dir = os.path.dirname(main_folder_name)
#                 # default_output_dir = os.path.join(attack_dir, "data")
#                 default_file = create_metrics_file(attack_dir, type_, class_map)
#                 if default_file:
#                     output_files.append(default_file)
#                 else:
#                     raise Exception(f"Failed to create default metrics file for {type_}")
            
#             if type_ == "XAI":
#                 xai_output_files = output_files
#             else:
#                 nonxai_output_files = output_files
    
#         return xai_output_files, nonxai_output_files

#     except Exception as e:
#         logger.error(f"Error in generate_individual_metrics: {str(e)}")
#         # Create default metrics files
#         attack_dir = os.path.dirname(main_folder_name)
#         output_dir_xai = os.path.join(attack_dir, "data")
#         output_dir_nonxai = os.path.join(attack_dir, "data")
        
#         xai_file = create_metrics_file(output_dir_xai, "XAI", xai_class_map)
#         nonxai_file = create_metrics_file(output_dir_nonxai, "NONXAI", nonxai_class_map)
        
#         if not (xai_file and nonxai_file):
#             logger.error("Failed to create one or both metrics files")
#             return [], []
        
#         return [xai_file], [nonxai_file]

# def get_percentage_difference(xai_df, nonxai_df, col):
#     """
#     Calculate percentage differences between XAI and non-XAI metrics.
#     """
#     xai_df = xai_df.copy()  # Added to avoid SettingWithCopyWarning
#     nonxai_df = nonxai_df.copy()  # Added to avoid SettingWithCopyWarning

#     xai_df.rename(columns={col: 'XAI'}, inplace=True)
#     nonxai_df.rename(columns={col: 'non-XAI'}, inplace=True)
    
#     merged_df = pd.merge(xai_df, nonxai_df, on='Class')
#     merged_df[["XAI","non-XAI"]] = merged_df[["XAI","non-XAI"]].apply(pd.to_numeric)

#     merged_df['% HIGHER'] = np.where(
#         (merged_df['XAI'] == 0) & (merged_df['non-XAI'] == 0), 0,  # Both are 0
#         np.where(
#             merged_df['non-XAI'] == 0, 100,  # Only non-XAI is 0
#             round(((merged_df['XAI'] - merged_df['non-XAI']) / merged_df['non-XAI']) * 100, 4)
#         )
#     )
    
#     merged_df['% HIGHER'] = merged_df['% HIGHER'].apply(lambda x: f"{x:.2f}%")

#     return merged_df

# def highlight_cells_logic(val, color_config):
#     try:
#         per_value = val[:-1]  # Remove the % sign
#         float_val = float(per_value)
#         if float_val < color_config["low"]["lt"]:
#             return f'background-color: red'
#         elif float_val >= color_config["medium"]["gt"] and float_val <= color_config["medium"]["lt"]:
#             return f'background-color: yellow'
#         else:
#             return f'background-color: green'
#     except ValueError:
#         pass
#     return ''

# def generate_combined_metrics(main_folder, xai_files, nonxai_files, experiment_name, class_map, classes_to_display, color_config, stop_metric="mAP50"):
#     """
#     Generate combined metrics for XAI and NONXAI models with color-coded visualization.
#     """
#     try:
#         # Verify files exist
#         if not xai_files or not nonxai_files:
#             logger.error("No input files provided")
#             return 0.0

#         xai_splits = []
#         nonxai_splits = []
#         columns_to_add = ["Precision", "Recall", "F1-score", "mAP50", "mAP50-95"]
        
#         # Read XAI files
#         for file in xai_files:
#             if os.path.exists(file):
#                 df = pd.read_excel(file, engine='openpyxl')
#                 for col in columns_to_add:
#                     df[f"weighted_{col}"] = df[col]*df["Instances"]
#                 xai_splits.append(df)
#             else:
#                 logger.warning(f"XAI file not found: {file}")
        
#         # Read non-XAI files
#         for file in nonxai_files:
#             if os.path.exists(file):
#                 df = pd.read_excel(file, engine='openpyxl')
#                 for col in columns_to_add:
#                     df[f"weighted_{col}"] = df[col]*df["Instances"]
#                 nonxai_splits.append(df)
#             else:
#                 logger.warning(f"non-XAI file not found: {file}")
        
#         if not xai_splits or not nonxai_splits:
#             logger.error("No valid input files found")
#             return 0.0
        
#         xai_filtered = []
#         for xai_df in xai_splits:
#             xai_filtered.append(xai_df[xai_df["Class"].isin(classes_to_display)])
        
#         nonxai_filtered = []
#         for nonxai_df in nonxai_splits:
#             nonxai_filtered.append(nonxai_df[nonxai_df["Class"].isin(classes_to_display)])
        
#         modified_columns = [f"weighted_{col}" for col in columns_to_add]
        
#         xai_df = pd.concat(xai_filtered).groupby('Class').sum().reset_index()
#         for col in modified_columns:
#             xai_df[col] = np.where(xai_df["Instances"] > 0, round(xai_df[col]/xai_df["Instances"],4),0)
        
#         nonxai_df = pd.concat(nonxai_filtered).groupby('Class').sum().reset_index()
#         for col in modified_columns:
#             nonxai_df[col] = np.where(nonxai_df["Instances"] > 0, round(nonxai_df[col]/nonxai_df["Instances"],4),0)
        
#         all_dfs = []
#         metric_average = 0
        
#         for col in modified_columns:
#             mod_xai_df = xai_df[["Class",col]]
#             mod_nonxai_df = nonxai_df[["Class",col]]
#             merged_df = get_percentage_difference(mod_xai_df, mod_nonxai_df, col)
#             merged_df = merged_df.sort_values(by='Class', key=lambda x: x.apply(custom_sort_key,args=(class_map,))).reset_index(drop=True)

#             if col == f"weighted_{stop_metric}":
#                 metric_values = np.array([float(x) for x in merged_df["XAI"].values])
#                 metric_average = metric_values.mean()
#             all_dfs.append(merged_df)
        
#         xai_df = pd.concat(xai_filtered).groupby('Class').std().reset_index()
#         nonxai_df = pd.concat(nonxai_filtered).groupby('Class').std().reset_index()
#         for col in columns_to_add:
#             mod_xai_df = xai_df[["Class",col]]
#             mod_nonxai_df = nonxai_df[["Class",col]]
#             merged_df = get_percentage_difference(mod_xai_df, mod_nonxai_df, col)
#             merged_df = merged_df.sort_values(by='Class', key=lambda x: x.apply(custom_sort_key,args=(class_map,))).reset_index(drop=True)
#             all_dfs.append(merged_df)    

#         headings_to_add = ["Comparison avg "+col if i < len(columns_to_add) else "Comparison std "+col for i,col in enumerate(modified_columns*2)]

#         combined_metrics_df = pd.concat([add_heading(df, headings_to_add[idx]) for idx,df in enumerate(all_dfs)])
#         combined_metrics_df = combined_metrics_df.reset_index().drop('index',axis=1)

#         # Create output directory if it doesn't exist
#         os.makedirs(main_folder, exist_ok=True)
        
#         output_file = os.path.join(main_folder, f"Comparison_{experiment_name}.xlsx")
#         with pd.ExcelWriter(output_file, engine='openpyxl', mode='w') as writer:
#             # Apply styling to the % HIGHER column only
#             styled_df = combined_metrics_df.style.applymap(
#                 highlight_cells_logic,
#                 color_config=color_config,
#                 subset=pd.IndexSlice[:, '% HIGHER']
#             )
#             styled_df.to_excel(writer, index=False)

#         logger.info(f"Stored combined metrics in {output_file}")
#         return metric_average

#     except Exception as e:
#         logger.error(f"Error in generate_combined_metrics: {str(e)}")
#         return 0.0


# if __name__ == "__main__":
#     # Support both YAML and JSON formats for backward compatibility
#     if os.path.exists("config/config.toml"):
#         with open("config/config.toml", "rb") as f:
#             config_file = tomli.load(f)
#     else:
#         logger.error("No TOML configuration file found in config/ directory.")
#         exit(1)

#     # class_map = config_file["class_map"]
#     # classes_to_display = config_file["metrics_evaluation"]["classes_to_display"]
#     # experiment_name = config_file["experiment_name"]
#     # file_paths = config_file["model_details"]
#     # color_config = config_file["metrics_evaluation"]["color_config"]

#     # generate_individual_metrics(experiment_name,class_map)
#     # generate_combined_metrics(experiment_name,class_map,classes_to_display)

#!/usr/bin/env python
# coding: utf-8



import pandas as pd
import numpy as np
import json
import yaml  # Added YAML import
import os
from pathlib import Path
from shapely.geometry import Polygon
from sklearn.metrics import average_precision_score
import logging
import tomli
import glob
import openpyxl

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
  

def custom_sort_key(class_name, class_map):
    return next((idx for idx, cl in enumerate(class_map.values()) if cl == class_name), float('inf'))

def calculate_iou(rect1_coords, rect2_coords):
    """Calculate IoU for bounding boxes (assumes xyxyxyxy format)."""
    rect1 = Polygon([(rect1_coords[i], rect1_coords[i + 1]) for i in range(0, 8, 2)])
    rect2 = Polygon([(rect2_coords[i], rect2_coords[i + 1]) for i in range(0, 8, 2)])
    intersection = rect1.intersection(rect2).area
    union = rect1.area + rect2.area - intersection
    return intersection / union if union > 0 else 0.0

# Parse a line from the prediction file
def parse_line_pred(line, bbox_format="xyxyxyxy"):
    from .bbox_utils import parse_annotation_line
    return parse_annotation_line(line, bbox_format)

# Parse a line from the ground truth file
def parse_line_gt(line, bbox_format="xyxyxyxy"):
    from .bbox_utils import parse_annotation_line
    class_id, coords, _ = parse_annotation_line(line, bbox_format)
    return class_id, coords, 1.0

# Function to filter detections by class
def filter_by_class(detections):
    filtered = {}
    for detection in detections:
        class_id, coords, confidence = detection
        if class_id not in filtered:
            filtered[class_id] = []
        filtered[class_id].append((coords, confidence))
    return filtered

def calculate_metrics_for_file(ground_truths, predictions):
    """
    Calculate metrics for a single file.
    
    Args:
        ground_truths (list): List of ground truth detections
        predictions (list): List of predicted detections
        
    Returns:
        dict: Dictionary containing metrics for each class
    """
    if not ground_truths or not predictions:
        return {}

    tp = []
    conf = []
    pred_cls = []
    target_cls = []

    for gt in ground_truths:
        target_cls.append(gt[0])

    # Track which ground truths have been matched (BUGFIX)
    matched_gts = set()
    
    for pred in predictions:
        pred_cls.append(pred[0])
        conf.append(pred[2])
        
        matched = False
        best_iou = 0
        best_gt_idx = -1
        
        # Find the best matching ground truth (highest IoU)
        for gt_idx, gt in enumerate(ground_truths):
            if gt[0] == pred[0] and gt_idx not in matched_gts:
                iou = calculate_iou(pred[1], gt[1])
                if iou >= 0.45 and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
        
        # If we found a valid match, mark it as matched
        if best_gt_idx >= 0:
            logging.info(f"Matched ground truth: {ground_truths[best_gt_idx]} with prediction: {pred}")
            logging.info(f"Box details: GT - {ground_truths[best_gt_idx][1]}, Pred - {pred[1]}")
            tp.append(1)
            matched_gts.add(best_gt_idx)
            matched = True
        
        if not matched:
            tp.append(0)

    tp = np.array(tp).reshape(-1, 1)
    conf = np.array(conf)
    pred_cls = np.array(pred_cls)
    target_cls = np.array(target_cls)

    tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values = ap_per_class(
        tp, conf, pred_cls, target_cls, plot=False, save_dir=Path('.'), names={})
    logging.info(f"true positives: {tp} false positives: {fp} precision: {p} recall: {r} f1 score: {f1} ap: {ap} unique classes: {unique_classes}")
    class_metrics = {}
    for i, class_id in enumerate(unique_classes):
        class_id_str = str(class_id)  # Ensure class_id is string
        class_metrics[class_id_str] = {
            'Precision': p[i],
            'Recall': r[i],
            'F1-score': f1[i],
            'TP': tp[i],
            'FP': fp[i],
            'FN': len(target_cls[target_cls == class_id_str]) - tp[i],
            'AP': ap[i].mean(),
            'mAP50': ap[i].mean(),
            'mAP50-95': 0.0,
            'Instances': len(target_cls[target_cls == class_id_str]),
            'confidence': conf[pred_cls == class_id_str].tolist()
        }

    return class_metrics

def ap_per_class(tp, conf, pred_cls, target_cls, plot=False, save_dir=Path(), names=(), eps=1e-16, prefix=""):
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]

    x, prec_values = np.linspace(0, 1, 1000), []

    ap, p_curve, r_curve = np.zeros((nc, tp.shape[1])), np.zeros((nc, 1000)), np.zeros((nc, 1000))
    for ci, c in enumerate(unique_classes):
        i = pred_cls == c
        n_l = nt[ci]
        n_p = i.sum()
        if n_p == 0 or n_l == 0:
            continue

        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)

        recall = tpc / (n_l + eps)
        r_curve[ci] = np.interp(-x, -conf[i], recall[:, 0], left=0)

        precision = tpc / (tpc + fpc)
        p_curve[ci] = np.interp(-x, -conf[i], precision[:, 0], left=1)

        for j in range(tp.shape[1]):
            ap[ci, j], mpre, mrec = compute_ap(recall[:, j], precision[:, j])
            if plot and j == 0:
                prec_values.append(np.interp(x, mrec, mpre))

    prec_values = np.array(prec_values)

    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    names = [v for k, v in names.items() if k in unique_classes]
    names = dict(enumerate(names))

    i = smooth(f1_curve.mean(0), 0.1).argmax()
    p, r, f1 = p_curve[:, i], r_curve[:, i], f1_curve[:, i]
    tp = (r * nt).round()
    fp = (tp / (p + eps) - tp).round()
    return tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values
def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    x = np.linspace(0, 1, 101)
    ap = np.trapz(np.interp(x, mrec, mpre), x)

    return ap, mpre, mrec

def smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]))
    return np.convolve(yp, np.ones(nf) / nf, mode='valid')

def process_folder(gt_folder, pred_folder, iouthresh=0.5, bbox_format="xyxyxyxy"):
    """
    Process a folder of ground truth and prediction files to calculate metrics.
    Only considers .txt files present in both folders.
    
    BUGFIX: Each ground truth box can only be matched to ONE prediction (the one with highest IoU).
    This prevents recall from exceeding 1.0.
    """
    gt_files = set([os.path.basename(f) for f in glob.glob(os.path.join(gt_folder, '*.txt'))])
    pred_files = set([os.path.basename(f) for f in glob.glob(os.path.join(pred_folder, '*.txt'))])
    matched_files = gt_files & pred_files

    all_tp = []
    all_conf = []
    all_pred_cls = []
    all_target_cls = []
    class_counts = {}

    # Initialize class_counts with all classes from ground truth
    for file in matched_files:
        file1_path = os.path.join(gt_folder, file)
        try:
            ground_truths = [parse_line_gt(line, bbox_format) for line in open(file1_path)]
            for gt in ground_truths:
                class_id = gt[0]
                if class_id not in class_counts:
                    class_counts[class_id] = 0
                class_counts[class_id] += 1
        except Exception as e:
            logger.error(f"Error processing ground truth file {file}: {e}")
            continue

    # Process predictions and calculate metrics
    for file in matched_files:
        file1_path = os.path.join(gt_folder, file)
        file2_path = os.path.join(pred_folder, file)

        try:
            ground_truths = [parse_line_gt(line, bbox_format) for line in open(file1_path)]
            predictions = [parse_line_pred(line, bbox_format) for line in open(file2_path)]
        except Exception as e:
            logger.error(f"Error processing {file}: {e}")
            continue

        for gt in ground_truths:
            all_target_cls.append(gt[0])

        # Track which ground truths have been matched to prevent double-counting (BUGFIX)
        matched_gts = set()
        
        for pred in predictions:
            all_pred_cls.append(pred[0])
            all_conf.append(pred[2])
            matched = False
            best_iou = 0
            best_gt_idx = -1
            
            # Find the best matching ground truth (highest IoU)
            for gt_idx, gt in enumerate(ground_truths):
                if str(gt[0]) == str(pred[0]) and gt_idx not in matched_gts:
                    iou = calculate_iou(pred[1], gt[1])
                    if iou >= iouthresh and iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
            
            # If we found a valid match, mark it as matched
            if best_gt_idx >= 0:
                all_tp.append(1)
                matched_gts.add(best_gt_idx)
                matched = True
            
            if not matched:
                all_tp.append(0)

    # Initialize metrics for all classes, even if no predictions
    all_class_metrics = {}
    for class_id in class_counts.keys():
        all_class_metrics[class_id] = {
            'Precision': 0.0,
            'Recall': 0.0,
            'F1-score': 0.0,
            'TP': 0,
            'FP': 0,
            'FN': class_counts[class_id],
            'AP': 0.0,
            'mAP50': 0.0,
            'mAP50-95': 0.0,
            'Instances': class_counts[class_id],
            'confidence': []
        }

    if all_tp:  # Only calculate metrics if we have predictions
        all_tp = np.array(all_tp).reshape(-1, 1)
        all_conf = np.array(all_conf)
        all_pred_cls = np.array(all_pred_cls)
        all_target_cls = np.array(all_target_cls)

        tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values = ap_per_class(
            all_tp, all_conf, all_pred_cls, all_target_cls, plot=False, save_dir=Path('.'), names={})

        for i, class_id in enumerate(unique_classes):
            class_id_str = str(class_id)  # Ensure class_id is string
            # Ensure the class exists in all_class_metrics (predictions might have classes not in ground truth)
            if class_id_str not in all_class_metrics:
                all_class_metrics[class_id_str] = {
                    'Precision': 0.0,
                    'Recall': 0.0,
                    'F1-score': 0.0,
                    'TP': 0,
                    'FP': 0,
                    'FN': 0,  # No ground truth instances for this class
                    'AP': 0.0,
                    'mAP50': 0.0,
                    'mAP50-95': 0.0,
                    'Instances': 0,  # No ground truth instances
                    'confidence': []
                }
            
            # Get the count for this class (0 if not in ground truth)
            class_count = class_counts.get(class_id_str, 0)
            
            all_class_metrics[class_id_str].update({
                'Precision': p[i],
                'Recall': r[i],
                'F1-score': f1[i],
                'TP': int(tp[i]),
                'FP': int(fp[i]),
                'FN': int(class_count - tp[i]),
                'AP': ap[i].mean(),
                'mAP50': ap[i].mean(),
                'confidence': all_conf[all_pred_cls == class_id_str].tolist()
            })

    return all_class_metrics, class_counts

def print_class_metrics(all_class_metrics, class_names, class_counts, classes_to_display):
    """
    Create a DataFrame with class metrics.
    
    Args:
        all_class_metrics (dict): Dictionary containing metrics for each class
        class_names (dict): Mapping of class IDs to class names
        class_counts (dict): Count of instances for each class
        classes_to_display (list): List of class names to include
        
    Returns:
        pd.DataFrame: DataFrame containing the metrics
    """
    cols = ["Class", "Instances", "Precision", "Recall", "F1-score", "mAP50", "mAP50-95"]
    df_rows = []
    
    for class_id, metrics in all_class_metrics.items():
        class_name = class_names.get(str(class_id))  # Convert class_id to string
        if class_name in classes_to_display:
            instances = metrics['Instances']
            precision = metrics['Precision']
            recall = metrics['Recall']
            f1_score = metrics['F1-score']
            map50 = metrics['mAP50']
            map50_95 = metrics['mAP50-95']
            
            # Ensure we have valid numeric values
            precision = float(precision) if not np.isnan(precision) else 0.0
            recall = float(recall) if not np.isnan(recall) else 0.0
            f1_score = float(f1_score) if not np.isnan(f1_score) else 0.0
            map50 = float(map50) if not np.isnan(map50) else 0.0
            map50_95 = float(map50_95) if not np.isnan(map50_95) else 0.0
            
            df_rows.append((
                class_name,
                instances,
                round(precision, 4),
                round(recall, 4),
                round(f1_score, 4),
                round(map50, 4),
                round(map50_95, 4)
            ))
    
    df = pd.DataFrame(df_rows, columns=cols)
    logger.info(f"Created DataFrame with {len(df)} rows and columns: {df.columns.tolist()}")
    return df

def add_heading(df, heading):
    """
    Add a heading row to a DataFrame.
    
    Args:
        df (pd.DataFrame): The DataFrame to add the heading to
        heading (str): The heading text to add
        
    Returns:
        pd.DataFrame: DataFrame with the heading added
    """
    # Create a new DataFrame with the heading
    heading_df = pd.DataFrame([[heading] + [''] * (len(df.columns) - 1)], columns=df.columns)
    # Concatenate the heading with the original DataFrame
    return pd.concat([heading_df, df], ignore_index=True)

def generate_individual_metrics(main_folder_name, model_details, experiment_name, xai_class_map, nonxai_class_map, classes_to_display, dest_dir=None, gt_dir=None, pred_dir=None, bbox_format="xyxyxyxy"):
    """
    Generate individual metrics for each model type (XAI and NONXAI).
    """
    # Extract attack type and value from experiment name
    parts = experiment_name.split('_')
    if len(parts) >= 3:
        attack_type = parts[-2]  # Second to last part
        attack_value = parts[-1]  # Last part
    else:
        attack_type = "unknown"
        attack_value = "unknown"

    experiments_to_run = ["XAI", "NONXAI"]
    xai_output_files = []
    nonxai_output_files = []
    
    def create_metrics_file(output_dir, type_, class_map, idx=1):
        """Helper function to create a metrics Excel file with default values"""
        try:
            # Create directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
            
            # Create DataFrame with default values
            empty_df = pd.DataFrame(columns=["Class", "Instances", "Precision", "Recall", "F1-score", "mAP50", "mAP50-95"])
            for class_name in classes_to_display:
                empty_df.loc[len(empty_df)] = [class_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0]
            
            empty_df = empty_df.sort_values(by='Class', key=lambda x: x.apply(lambda y: custom_sort_key(y, class_map))).reset_index(drop=True)
            
            # Create file path
            file_path = os.path.join(output_dir, f"{type_}_{attack_type}_{attack_value}_{idx}.xlsx")
            
            # Write to Excel
            with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
                empty_df.to_excel(writer, index=False)
                
            logger.info(f"Created metrics Excel file for {type_} at {file_path}")
            return file_path
        except Exception as e:
            logger.error(f"Failed to create metrics Excel file for {type_}: {str(e)}")
            return None
    
    try:
        for type_ in experiments_to_run:
            class_map = xai_class_map if type_ == "XAI" else nonxai_class_map
            output_files = []
            
            if type_ not in model_details:
                logger.error(f"Model type {type_} not found in model_details")
                continue
            
            # First collect all metrics
            for idx, model in enumerate(model_details[type_], 1):
                # main_folder_name points to images dir, so go up one level to attack dir, then to data dir
                attack_dir = os.path.dirname(main_folder_name)
                output_dir = os.path.join(attack_dir, "data")
                
                pred_folder = model.get("pred_file", "NOT_SET")
                gt_folder = model.get("label_file", "NOT_SET")
                
                # Verify folders exist
                if not os.path.exists(pred_folder):
                    logger.error(f"Prediction folder not found: {pred_folder}")
                    continue
                if not os.path.exists(gt_folder):
                    logger.error(f"Ground truth folder not found: {gt_folder}")
                    continue

                # Calculate P and R at 0.45 IOU
                metrics_forpr, class_counts = process_folder(gt_folder, pred_folder, 0.45, bbox_format)
                if not metrics_forpr:
                    logger.warning(f"No metrics generated for {type_} model {idx} at 0.45 IOU")
                    continue

                # Calculate mAP50 at 0.50 IOU
                metrics_formap50, _ = process_folder(gt_folder, pred_folder, 0.50, bbox_format)
                if not metrics_formap50:
                    logger.warning(f"No metrics generated for {type_} model {idx} at 0.50 IOU")
                    continue

                # Copy mAP50
                for ele, ele50 in zip(metrics_forpr.values(), metrics_formap50.values()):
                    ele['mAP50'] = ele50['mAP50']
                    ele['mAP50-95'] = 0.0

                # Calculate mAP50-95
                metrics_formap_list = []
                for thresh in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
                    metrics_formap_, _ = process_folder(gt_folder, pred_folder, thresh, bbox_format)
                    if metrics_formap_:
                        metrics_formap_list.append(metrics_formap_)

                if metrics_formap_list:
                    # Adding mAP50-95 values
                    for ele in metrics_formap_list:
                        for i, j in zip(metrics_forpr.values(), ele.values()):
                            i['mAP50-95'] = i['mAP50-95'] + j['mAP50']

                    # Dividing by number of successful thresholds for average
                    num_thresholds = len(metrics_formap_list)
                    for ele in metrics_forpr.values():
                        ele['mAP50-95'] = ele['mAP50-95'] / num_thresholds

                cur_df = print_class_metrics(metrics_forpr, class_map, class_counts, set(classes_to_display))
                if not cur_df.empty:
                    cur_df = cur_df.sort_values(by='Class', key=lambda x: x.apply(lambda y: custom_sort_key(y, class_map))).reset_index(drop=True)
                    file_path = os.path.join(output_dir, f"{type_}_{attack_type}_{attack_value}_{idx}.xlsx")
                    os.makedirs(output_dir, exist_ok=True)
                    with pd.ExcelWriter(file_path, engine='openpyxl', mode='w') as writer:
                        cur_df.to_excel(writer, index=False)
                    output_files.append(file_path)
                    logger.info(f"Saved metrics for {type_} model {idx} to {file_path}")
            
            # If no metrics were created, create a default file
            if not output_files:
                logger.warning(f"No metrics were generated for {type_} models. Creating default metrics file.")
                # Create default output directory
                attack_dir = os.path.dirname(main_folder_name)
                # default_output_dir = os.path.join(attack_dir, "data")
                default_file = create_metrics_file(attack_dir, type_, class_map)
                if default_file:
                    output_files.append(default_file)
                else:
                    raise Exception(f"Failed to create default metrics file for {type_}")
            
            if type_ == "XAI":
                xai_output_files = output_files
            else:
                nonxai_output_files = output_files
    
        return xai_output_files, nonxai_output_files

    except Exception as e:
        logger.error(f"Error in generate_individual_metrics: {str(e)}")
        # Create default metrics files
        attack_dir = os.path.dirname(main_folder_name)
        output_dir_xai = os.path.join(attack_dir, "data")
        output_dir_nonxai = os.path.join(attack_dir, "data")
        
        xai_file = create_metrics_file(output_dir_xai, "XAI", xai_class_map)
        nonxai_file = create_metrics_file(output_dir_nonxai, "NONXAI", nonxai_class_map)
        
        if not (xai_file and nonxai_file):
            logger.error("Failed to create one or both metrics files")
            return [], []
        
        return [xai_file], [nonxai_file]

def get_percentage_difference(xai_df, nonxai_df, col):
    """
    Calculate percentage differences between XAI and non-XAI metrics.
    """
    xai_df = xai_df.copy()  # Added to avoid SettingWithCopyWarning
    nonxai_df = nonxai_df.copy()  # Added to avoid SettingWithCopyWarning

    xai_df.rename(columns={col: 'XAI'}, inplace=True)
    nonxai_df.rename(columns={col: 'non-XAI'}, inplace=True)
    
    merged_df = pd.merge(xai_df, nonxai_df, on='Class')
    merged_df[["XAI","non-XAI"]] = merged_df[["XAI","non-XAI"]].apply(pd.to_numeric)

    merged_df['% HIGHER'] = np.where(
        (merged_df['XAI'] == 0) & (merged_df['non-XAI'] == 0), 0,  # Both are 0
        np.where(
            merged_df['non-XAI'] == 0, 100,  # Only non-XAI is 0
            round(((merged_df['XAI'] - merged_df['non-XAI']) / merged_df['non-XAI']) * 100, 4)
        )
    )
    
    merged_df['% HIGHER'] = merged_df['% HIGHER'].apply(lambda x: f"{x:.2f}%")

    return merged_df

def highlight_cells_logic(val, color_config):
    try:
        per_value = val[:-1]  # Remove the % sign
        float_val = float(per_value)
        if float_val < color_config["low"]["lt"]:
            return f'background-color: red'
        elif float_val >= color_config["medium"]["gt"] and float_val <= color_config["medium"]["lt"]:
            return f'background-color: yellow'
        else:
            return f'background-color: green'
    except ValueError:
        pass
    return ''

def generate_combined_metrics(main_folder, xai_files, nonxai_files, experiment_name, class_map, classes_to_display, color_config, stop_metric="mAP50"):
    """
    Generate combined metrics for XAI and NONXAI models with color-coded visualization.
    """
    try:
        # Verify files exist
        if not xai_files or not nonxai_files:
            logger.error("No input files provided")
            return 0.0

        xai_splits = []
        nonxai_splits = []
        columns_to_add = ["Precision", "Recall", "F1-score", "mAP50", "mAP50-95"]
        
        # Read XAI files
        for file in xai_files:
            if os.path.exists(file):
                df = pd.read_excel(file, engine='openpyxl')
                for col in columns_to_add:
                    df[f"weighted_{col}"] = df[col]*df["Instances"]
                xai_splits.append(df)
            else:
                logger.warning(f"XAI file not found: {file}")
        
        # Read non-XAI files
        for file in nonxai_files:
            if os.path.exists(file):
                df = pd.read_excel(file, engine='openpyxl')
                for col in columns_to_add:
                    df[f"weighted_{col}"] = df[col]*df["Instances"]
                nonxai_splits.append(df)
            else:
                logger.warning(f"non-XAI file not found: {file}")
        
        if not xai_splits or not nonxai_splits:
            logger.error("No valid input files found")
            return 0.0
        
        xai_filtered = []
        for xai_df in xai_splits:
            xai_filtered.append(xai_df[xai_df["Class"].isin(classes_to_display)])
        
        nonxai_filtered = []
        for nonxai_df in nonxai_splits:
            nonxai_filtered.append(nonxai_df[nonxai_df["Class"].isin(classes_to_display)])
        
        modified_columns = [f"weighted_{col}" for col in columns_to_add]
        
        xai_df = pd.concat(xai_filtered).groupby('Class').sum().reset_index()
        for col in modified_columns:
            xai_df[col] = np.where(xai_df["Instances"] > 0, round(xai_df[col]/xai_df["Instances"],4),0)
        
        nonxai_df = pd.concat(nonxai_filtered).groupby('Class').sum().reset_index()
        for col in modified_columns:
            nonxai_df[col] = np.where(nonxai_df["Instances"] > 0, round(nonxai_df[col]/nonxai_df["Instances"],4),0)
        
        all_dfs = []
        metric_average = 0
        
        for col in modified_columns:
            mod_xai_df = xai_df[["Class",col]]
            mod_nonxai_df = nonxai_df[["Class",col]]
            merged_df = get_percentage_difference(mod_xai_df, mod_nonxai_df, col)
            merged_df = merged_df.sort_values(by='Class', key=lambda x: x.apply(custom_sort_key,args=(class_map,))).reset_index(drop=True)

            if col == f"weighted_{stop_metric}":
                metric_values = np.array([float(x) for x in merged_df["XAI"].values])
                metric_average = metric_values.mean()
            all_dfs.append(merged_df)
        
        xai_df = pd.concat(xai_filtered).groupby('Class').std().reset_index()
        nonxai_df = pd.concat(nonxai_filtered).groupby('Class').std().reset_index()
        for col in columns_to_add:
            mod_xai_df = xai_df[["Class",col]]
            mod_nonxai_df = nonxai_df[["Class",col]]
            merged_df = get_percentage_difference(mod_xai_df, mod_nonxai_df, col)
            merged_df = merged_df.sort_values(by='Class', key=lambda x: x.apply(custom_sort_key,args=(class_map,))).reset_index(drop=True)
            all_dfs.append(merged_df)    

        headings_to_add = ["Comparison avg "+col if i < len(columns_to_add) else "Comparison std "+col for i,col in enumerate(modified_columns*2)]

        combined_metrics_df = pd.concat([add_heading(df, headings_to_add[idx]) for idx,df in enumerate(all_dfs)])
        combined_metrics_df = combined_metrics_df.reset_index().drop('index',axis=1)

        # Create output directory if it doesn't exist
        os.makedirs(main_folder, exist_ok=True)
        
        output_file = os.path.join(main_folder, f"Comparison_{experiment_name}.xlsx")
        with pd.ExcelWriter(output_file, engine='openpyxl', mode='w') as writer:
            # Apply styling to the % HIGHER column only
            styled_df = combined_metrics_df.style.applymap(
                highlight_cells_logic,
                color_config=color_config,
                subset=pd.IndexSlice[:, '% HIGHER']
            )
            styled_df.to_excel(writer, index=False)

        logger.info(f"Stored combined metrics in {output_file}")
        return metric_average

    except Exception as e:
        logger.error(f"Error in generate_combined_metrics: {str(e)}")
        return 0.0


if __name__ == "__main__":
    # Support both YAML and JSON formats for backward compatibility
    if os.path.exists("config/config.toml"):
        with open("config/config.toml", "rb") as f:
            config_file = tomli.load(f)
    else:
        logger.error("No TOML configuration file found in config/ directory.")
        exit(1)

    # class_map = config_file["class_map"]
    # classes_to_display = config_file["metrics_evaluation"]["classes_to_display"]
    # experiment_name = config_file["experiment_name"]
    # file_paths = config_file["model_details"]
    # color_config = config_file["metrics_evaluation"]["color_config"]

    # generate_individual_metrics(experiment_name,class_map)
    # generate_combined_metrics(experiment_name,class_map,classes_to_display)

