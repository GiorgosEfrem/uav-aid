import os
import xml.etree.ElementTree as ET
import pandas as pd





############################################ READ XML FILES AND RETURN CONTENTS ##########################################
def read_xml_file(xml_file_path: str, 
                  output_format: str='dict'):
    
    """
    Parses an XML file containing CFD case data and returns its contents in a structured format.

    Parameters
    ----------
    xml_file_path : str
        The path of the XML file to parse.
    output_format : str, optional
        Specifies the format for the parsed data. 
        - 'dict' (default): Returns all sections as Python dictionaries.
        - 'dataframe': Returns the "Results" section as a pandas DataFrame, while other sections remain as dictionaries.

    Returns
    -------
    dict
        A dictionary containing the parsed data with the following keys:
        - 'CaseID': str or None
            The ID of the CFD case, extracted from the root element's `ID` attribute.
        - 'Directories': dict or None
            A dictionary containing directory paths:
            - 'GeneralDirectory': Path to the general directory.
            - 'FolderDirectory': Path to the folder directory.
        - 'Geometry': dict or None
            A dictionary containing geometric properties of the case:
            - 'NumOfSections', 'Span', 'Chords', 'Twist', 'Sweep', 'Dihedral', etc.
        - 'FlightConditions': dict or None
            A dictionary containing flight condition parameters:
            - 'Speed', 'Altitude', 'Density', 'Temperature', etc.
        - 'Mesh': dict or None
            A dictionary containing mesh-related parameters:
            - 'YPlus', 'FirstLayerHeight', 'InflationLayerHeight', etc.
        - 'Solution': dict or None
            A dictionary containing solution parameters:
            - 'CPU', 'Processors', 'GPU', 'IterationInterval', etc.
        - 'Results': pandas.DataFrame or None
            A DataFrame containing the results for different angles of attack (AoA) if `output_format='dataframe'`.
            Otherwise, a list of dictionaries.
        - 'CaseFlags': dict or None
            A dictionary containing case flags and convergence percentage.
            
    Notes
    -----
    - If an XML section is missing or invalid, the corresponding key will have a value of `None`.
    - If `output_format='dataframe'`, only the "Results" section is returned as a pandas DataFrame; all other sections remain dictionaries.
    """
    
    
    #### Check if XML file exists ####
    if not os.path.exists(xml_file_path):
        raise FileNotFoundError(f"The specified file does not exist: {xml_file_path}")
    
    
    #### Parse the XML file ####
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    
    # Extract the ID attribute from the root element
    case_id = root.attrib.get('ID')
    
    # Function to extract text of a child element
    def get_text(element, tag):
        if element is not None:
            child = element.find(tag)
            return child.text if child is not None else None
        return None
    
    
    #### Extract data ####
    # Directories
    directories_tree = root.find('Directories')
    if directories_tree is not None:
        directories = {
            'GeneralDirectory': get_text(directories_tree, 'GeneralDirectory'),
            'FolderDirectory': get_text(directories_tree, 'FolderDirectory'),
        }
    else:
        directories = None
    
    
    # Geometry
    geometry_tree = root.find('Geometry')
    if geometry_tree is not None:
        geometry = {
            'NumOfSections': int(get_text(geometry_tree, 'NumOfSections')),
            'Span': list(map(float, get_text(geometry_tree, 'Span').split())) if geometry_tree.find('Span') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'Chords': list(map(float, get_text(geometry_tree, 'Chords').split())) if geometry_tree.find('Chords') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'Twist': list(map(float, get_text(geometry_tree, 'Twist').split())) if geometry_tree.find('Twist') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'Sweep': list(map(float, get_text(geometry_tree, 'Sweep').split())) if geometry_tree.find('Sweep') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'Dihedral': list(map(float, get_text(geometry_tree, 'Dihedral').split())) if geometry_tree.find('Dihedral') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'SweepLoc': list(map(float, get_text(geometry_tree, 'SweepLoc').split())) if geometry_tree.find('SweepLoc') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'TwistLoc': list(map(float, get_text(geometry_tree, 'TwistLoc').split())) if geometry_tree.find('TwistLoc') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'MAC': float(get_text(geometry_tree, 'MAC')) if geometry_tree.find('MAC') is not None else None,
            'Surface': float(get_text(geometry_tree, 'Surface')) if geometry_tree.find('Surface') is not None else None,
            'AR': float(get_text(geometry_tree, 'AR')) if geometry_tree.find('AR') is not None else None,
            'TEcutThickness': list(map(float, get_text(geometry_tree, 'TEcutThickness').split())) if geometry_tree.find('TEcutThickness') is not None else [None for _ in range(int(get_text(geometry_tree, 'NumOfSections')))],
            'Time': float(get_text(geometry_tree, 'Time')) if geometry_tree.find('Time') is not None else None
        }    
    else:
        geometry = None
    
    
    # Flight Conditions
    flight_conditions_tree = root.find('FlightConditions')
    if flight_conditions_tree is not None:
        flight_conditions = {
            'Speed': float(get_text(flight_conditions_tree, 'Speed')) if flight_conditions_tree.find('Speed') is not None else None,
            'Altitude': float(get_text(flight_conditions_tree, 'Altitude')) if flight_conditions_tree.find('Altitude') is not None else None,
            'Density': float(get_text(flight_conditions_tree, 'Density')) if flight_conditions_tree.find('Density') is not None else None,
            'Temperature': float(get_text(flight_conditions_tree, 'Temperature')) if flight_conditions_tree.find('Temperature') is not None else None,
            'Pressure': float(get_text(flight_conditions_tree, 'Pressure')) if flight_conditions_tree.find('Pressure') is not None else None,
            'DynamicViscosity': float(get_text(flight_conditions_tree, 'DynamicViscosity')) if flight_conditions_tree.find('DynamicViscosity') is not None else None,
            'KinematicViscosity': float(get_text(flight_conditions_tree, 'KinematicViscosity')) if flight_conditions_tree.find('KinematicViscosity') is not None else None,
            'ReynoldsNumber': float(get_text(flight_conditions_tree, 'ReynoldsNumber')) if flight_conditions_tree.find('ReynoldsNumber') is not None else None,
            'MachNumber': float(get_text(flight_conditions_tree, 'MachNumber')) if flight_conditions_tree.find('MachNumber') is not None else None
        }
    else:
        flight_conditions = None
    
    
    # Mesh
    mesh_tree = root.find('Mesh')
    if mesh_tree is not None:
        mesh = {
            'YPlus': float(get_text(mesh_tree, 'YPlus')) if mesh_tree.find('YPlus') is not None else None,
            'FirstLayerHeight': float(get_text(mesh_tree, 'FirstLayerThickness')) if mesh_tree.find('FirstLayerThickness') is not None else None,
            'InflationLayerHeight': float(get_text(mesh_tree, 'TotalBoundaryLayerHeight')) if mesh_tree.find('TotalBoundaryLayerHeight') is not None else None,
            'MeshedSuccessfully': get_text(mesh_tree, 'MeshedSuccessfully') == 'True' if mesh_tree.find('MeshedSuccessfully') is not None else None,
            'NumOfElements': int(get_text(mesh_tree, 'NumOfElements')) if mesh_tree.find('NumOfElements') is not None else None,
            'GridIndependencyFlag': get_text(mesh_tree, 'GridIndependencyFlag') == 'True' if mesh_tree.find('GridIndependencyFlag') is not None else None,
            'ScaleFactor': float(get_text(mesh_tree, 'ScaleFactor')) if mesh_tree.find('ScaleFactor') is not None else None,
            'TimeToMesh': float(get_text(mesh_tree, 'TimeToMesh')) if mesh_tree.find('TimeToMesh') is not None else None,
            'TimeToWrite': float(get_text(mesh_tree, 'TimeToWrite')) if mesh_tree.find('TimeToWrite') is not None else None
        }
    else:
        mesh = None
        
        
        
    # Solution
    solution_tree = root.find('Solution')
    if solution_tree is not None:
        solution = {
            'CPU': get_text(solution_tree, 'CPU') == 'True' if solution_tree.find('CPU') is not None else None,
            'Processors': int(get_text(solution_tree, 'Processors')) if solution_tree.find('Processors') is not None else None,
            'GPU': get_text(solution_tree, 'GPU') == 'True' if solution_tree.find('GPU') is not None else None,
            'IterationInterval': int(get_text(solution_tree, 'IterationInterval')) if solution_tree.find('IterationInterval') is not None else None,
            'ResidualFlag': float(get_text(solution_tree, 'ResidualFlag')) if solution_tree.find('ResidualFlag') is not None else None,
            'MaxIterations': int(get_text(solution_tree, 'MaxIterations')) if solution_tree.find('MaxIterations') is not None else None,
            'StartCheck': int(get_text(solution_tree, 'StartCheck')) if solution_tree.find('StartCheck') is not None else None,
            'PastIterationsWindow': int(get_text(solution_tree, 'PastIterationsWindow')) if solution_tree.find('PastIterationsWindow') is not None else None,
            'PeriodicityStartCheck': int(get_text(solution_tree, 'PeriodicityStartCheck')) if solution_tree.find('PeriodicityStartCheck') is not None else None,
            'PeriodicityWindow': int(get_text(solution_tree, 'PeriodicityWindow')) if solution_tree.find('PeriodicityWindow') is not None else None,
            'TimeToLaunchFluent': float(get_text(solution_tree, 'TimeToLaunchFluent')) if solution_tree.find('TimeToLaunchFluent') is not None else None,
            'TimeToLoadFile': float(get_text(solution_tree, 'TimeToLoadFile')) if solution_tree.find('TimeToLoadFile') is not None else None,
            'TimeToSetupSimulation': float(get_text(solution_tree, 'TimeToSetupSimulation')) if solution_tree.find('TimeToSetupSimulation') is not None else None,
            'TimeToInitialize': float(get_text(solution_tree, 'TimeToInitialize')) if solution_tree.find('TimeToInitialize') is not None else None
        }
    else:
        solution = None
    
    
    # Results
    results_tree = root.find('Results')
    if results_tree is not None:
        results = []
        for result in results_tree:
            aoa = result.tag.split('_')[1]  # Extract AoA
            results.append({
                'AoA': aoa,
                **{key: float(value) if key != 'Convergence' else value == 'True'
                   for key, value in result.attrib.items()}
            })
        if output_format == 'dataframe':
            results = pd.DataFrame(results)
    else:
        results = None
    
    
    # Case Flags
    case_flags_tree = root.find('CaseFlags')
    if case_flags_tree is not None:
        case_flags = {
            'ConvergencePercentage': float(get_text(case_flags_tree, 'ConvergencePercentage')) if case_flags_tree.find('ConvergencePercentage') is not None else None,
            'DidItStall': get_text(case_flags_tree, 'DidItStall') == 'True' if case_flags_tree.find('DidItStall') is not None else None,
            'RecheckConvergence': get_text(case_flags_tree, 'RecheckConvergence') == 'True' if case_flags_tree.find('RecheckConvergence') is not None else None,
            'RecheckStall': get_text(case_flags_tree, 'RecheckStall') == 'True' if case_flags_tree.find('RecheckStall') is not None else None,
            'RecheckYplus': get_text(case_flags_tree, 'RecheckYplus') == 'True' if case_flags_tree.find('RecheckYplus') is not None else None
        }
    else:
        case_flags = None
    
    
    # Combine into a dictionary
    parsed_data = {
        'CaseID': case_id,
        'Directories': directories,
        'Geometry': geometry,
        'FlightConditions': flight_conditions,
        'Mesh': mesh,
        'Solution': solution,
        'Results': results,
        'CaseFlags': case_flags
    }
    
    return parsed_data






if __name__ == "__main__":
    # Example usage
    xml_file_path = "path/to/your/file.xml"
    parsed_data = read_xml_file(xml_file_path, output_format='dataframe')
    print(parsed_data)