import os
from shapely.geometry import Polygon
import networkx as nx

class PlaneDetectionPostProcessing:
    def __init__(self, id_name, association_dict,main_dict=None):
        """
        Initialize the ShipDetectionPostProcessing class.

        Args:
            id_name (dict): Mapping of class IDs to class names.
            association_dict (dict): Mapping of main classes to their associated subclasses.
        """
        self.id_name = id_name
        self.association_dict = association_dict
        self.main_classes = list(association_dict.keys())

    def format_line(self, entry):
        """
        Format an entry as a string line.

        Args:
            entry (tuple): A tuple containing class ID, coordinates, and confidence.

        Returns:
            str: The formatted line.
        """
        class_id = entry[0]
        coords = ' '.join(map(str, entry[1])) if entry[1] is not None else ''
        confidence = entry[2]
        return f"{class_id} {coords} {confidence}\n"

    def calculate_overlap(self, coords1, coords2, overlap_confidence):
        """
        Calculate the overlap ratio between two polygons.

        Args:
            coords1 (list): Coordinates of the first polygon.
            coords2 (list): Coordinates of the second polygon.
            overlap_confidence (float): Overlap confidence threshold.

        Returns:
            bool: True if the overlap ratio is greater than or equal to the overlap confidence, False otherwise.
        """
        if coords1 is None or coords2 is None:
            return False

        poly1 = Polygon([(coords1[i], coords1[i + 1]) for i in range(0, len(coords1), 2)])
        poly2 = Polygon([(coords2[i], coords2[i + 1]) for i in range(0, len(coords2), 2)])

        intersection_area = poly1.intersection(poly2).area
        union_area = poly1.union(poly2).area

        if union_area == 0:
            return False

        overlap_ratio = intersection_area / union_area
        return overlap_ratio >= overlap_confidence

    def parse_line(self, line):
        """
        Parse a line from the input file.

        Args:
            line (str): The line to parse.

        Returns:
            tuple: A tuple containing class ID, coordinates, and confidence.
        """
        parts = line.strip().split()
        class_id = int(parts[0])
        coords = list(map(float, parts[1:-1])) if len(parts) > 2 else None
        confidence = float(parts[-1])
        return class_id, coords, confidence

    def post_processing_logic(self, full_path, filename, output_folder):
        """
        Apply post-processing logic to a single file.
    
        Args:
            full_path (str): The full path of the input file.
            filename (str): The name of the input file.
            output_folder (str): The path of the output folder.
    
        Returns:
            int: The number of entries deleted.
        """

        #Read file
        with open(full_path, 'r') as file:
            lines = file.readlines()
        entries = [self.parse_line(line) for line in lines]
    
    
        #Get entries with main classes.
        main_class_indices = []
        for i,entry in enumerate(entries):
            if entry[0] in self.association_dict.keys():
                main_class_indices.append(i)
    
        # print("Main Class Indices: ",main_class_indices)
    
        #Get entries with part classes entries
        #This dict will contain the indices of the subclass but with associative subclass indices
        part_class_indices = {} 
        for keys in self.association_dict.keys():
            part_class_indices[keys]=[]
    
        sub_class_indices = [i for i in range(len(entries)) if i not in main_class_indices]
        #print("Sub class indices: ", sub_class_indices)

        main_classes =list(self.association_dict.keys())
    
        for i in sub_class_indices:
            for main_class in  main_classes:
                if entries[i][0] in self.association_dict[main_class]:
                    part_class_indices[main_class].append(i)
                    break
    
        # print("Indices of the part class wrt main class: ",part_class_indices)
        G = nx.Graph()
        for i in main_class_indices:
            for j in main_class_indices:
                if i !=j:
                    if self.calculate_overlap(rect1_coords=entries[i][1],rect2_coords=entries[j][1],overlap_confidence=0.7):
                        G.add_edge(i,j)
    
        overlapping_sets = list(nx.connected_components(G))
        contestant_list =[]
        for item in overlapping_sets:
            contestant_list.append(list(item))
    
        print("Main class contestants: ",contestant_list)
    
        #Looking in the sub parts per contestant and voting:
        winners =[]
        for contestants in contestant_list:
            confidence_vote = []
            for contestant in contestants:
                id_of_contestant = entries[contestant][0]
                contestant_conf = entries[contestant][2]
                associated_sub_classes = self.association_dict[id_of_contestant]
                for i in sub_class_indices:
                    if entries[i][0] in associated_sub_classes:
                        if(self.calculate_overlap(entries[contestant][1],entries[i][1],overlap_confidence=0.9)):
                            contestant_conf += entries[i][2]
                
                confidence_vote.append(contestant_conf)
            max_index = confidence_vote.index(max(confidence_vote))
            winners.append(contestants[max_index])
            
    
    
        # print(winners)        
    
        #Getting losers from the main class
        #After getting the losers take all entries except losers
        losers = []
        for contestants in contestant_list:
            for contestant in contestants:
                if contestant in winners:
                    pass
                else:
                    losers.append(contestant)
    
        print("Losers: ",losers)
        #delete losers from the main class list
    
        final_entries = []
        for i,entry in enumerate(entries):
            if i in losers:
                pass
            else:
                final_entries.append(entry)
    
        # print(len(final_entries))
        # print(len(entries))
            
        final_filename = os.path.join(output_folder, filename)
        
        with open(final_filename, 'w') as file:
            for entry in final_entries:
                file.write(self.format_line(entry))
        return len(losers)

    def process_folder(self, folder_path, output_folder):
        """
        Process all files in a folder.

        Args:
            folder_path (str): The path of the input folder.
            output_folder (str): The path of the output folder.

        Returns:
            int: The total number of boxes deleted.
        """
        count = 0
        for filename in os.listdir(folder_path):
            if filename.endswith('.txt'):
                full_path = os.path.join(folder_path, filename)
                print(f"Processed {filename}")
                count += self.post_processing_logic(full_path, filename, output_folder)
        print('Total Boxes deleted:', count)
        return count