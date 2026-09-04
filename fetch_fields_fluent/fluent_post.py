import os
import subprocess
import numpy as np
import pandas as pd
import time
from scipy.stats import qmc
from scipy.interpolate import interp1d
import ansys.fluent.core as pyfluent
from ansys.fluent.core.services.field_data import SurfaceDataType
from ansys.fluent.core import SurfaceFieldDataRequest, ScalarFieldDataRequest



class post_processor():
    
    
    ############################ CONSTRUCTOR #############################
    def __init__(self, gpu=None, show_gui=None, processor_count=None, debug_mode=False):
        
        self.start_time_init = time.time()
        
        if processor_count is None:
            processor_count = 1 if gpu else 4  # Default based on gpu
        
        if show_gui == True:
            gui = "gui"  
        else:
            gui = "no_graphics"
        
        if debug_mode == True:
            close_fluent = False
        else:
            close_fluent = True
        
        if gpu == True:
            print("Launching Fluent solver...")
            self.solver = pyfluent.launch_fluent(
                dimension=3, 
                precision='double', 
                mode="solver", 
                gpu=gpu, 
                processor_count=processor_count, 
                ui_mode=gui, 
                additional_arguments="-cflush", 
                cleanup_on_exit=close_fluent,
            )
            print("Fluent solver launched successfully.")
            
        else:
            print("Launching Fluent solver...")
            self.solver = pyfluent.launch_fluent(
                dimension=pyfluent.Dimension.THREE, 
                precision="double", 
                processor_count=processor_count, 
                mode=pyfluent.FluentMode.SOLVER, 
                ui_mode=gui,
                # additional_arguments="-g -ssh -t$SLURM_NTASKS -i",
                cleanup_on_exit=close_fluent)
            print("Fluent solver launched successfully.")
            
        self.time_to_launch_fluent = time.time() - self.start_time_init
        
        
    ############################ HELPER FUNCTIONS #############################
    def __nearest_neighbor_perimeter_trace(points_2d, start_idx=None):
        """
        Naive nearest-neighbor ordering around the perimeter.
        Returns (perimeter_path, visited_indices).
        The starting index can be forced or default to the leftmost point (LE).
        """
        N = len(points_2d)
        if N < 2:
            return points_2d, list(range(N))

        # Default start: leading edge = min x
        if start_idx is None:
            start_idx = np.argmin(points_2d[:,0])

        visited = [False]*N
        visited[start_idx] = True
        visited_indices = [start_idx]
        
        current_idx = start_idx
        for _ in range(N-1):
            current_pt = points_2d[current_idx]
            best_dist = float("inf")
            best_j = None
            for j in range(N):
                if not visited[j]:
                    dist = np.linalg.norm(points_2d[j] - current_pt)
                    if dist < best_dist:
                        best_dist = dist
                        best_j = j
            visited[best_j] = True
            visited_indices.append(best_j)
            current_idx = best_j
            
        perimeter_path = points_2d[visited_indices]
        return perimeter_path, visited_indices


    def __resample_airfoil_curve(perimeter, n_points=200):
        
        # Define number of points to resample
        # Generate uniform parameter space
        param = np.linspace(0, 1, len(perimeter))
        new_param = np.linspace(0, 1, n_points)

        # Interpolation functions
        interp_x = interp1d(param, perimeter[:, 0], kind='linear')
        interp_y = interp1d(param, perimeter[:, 1], kind='linear')
        
        # Resampled arrays
        return np.column_stack((interp_x(new_param), interp_y(new_param)))
    
    
    def __resample_ff_vars(field_var, n_points):
        param = np.linspace(0, 1, len(field_var))
        new_param = np.linspace(0, 1, n_points)
        interp_p = interp1d(param, field_var, kind='linear')
        return interp_p(new_param)
    
    
    
    ############################# FUNCTION TO READ CAS AND DAT FILES INTO FLUENT #############################
    def load_case_and_dat(self, case_filepath):
        
        self.start_time_load = time.time()
        
        self.case_filepath = case_filepath
        
        # Check if the file exists
        if os.path.exists(self.case_filepath):
            print("The file exists.")
            print("Proceeding!")
        else:
            print("The file does not exist...")
            raise FileNotFoundError
        
        print(f"\nLoading Fluent case file: {self.case_filepath}")
        self.solver.settings.file.read_case_data(file_name=self.case_filepath)
        print("Case file successfully loaded.")
        
        self.time_to_load_file = time.time() - self.start_time_load

    
    
    ############################# FUNCTION TO EXTRACT THE REQUESTED FLOW FIELD DATA ON ISO SURFACES #############################
    def get_ff_vars_iso_surf(self, 
                             b_2, y_percent=[0.2, 0.8], 
                             requested_field_vars=["skin-friction-coef", 
                                                   "wall-shear", 
                                                   "pressure"], 
                             iso_surf_field="velocity-magnitude", 
                             iso_value=0.0,
                             resample=True,
                             num_points=200):
        
        # Convert [N x 3] into [N x 2] by keeping x and z only.
        def __extract_2d_coords(pts_3d):
            return pts_3d[:, [0, 2]]  # (x,z)
        
        results_map = {}
        
        # Iterate over the requested slices
        for idx, y_loc in enumerate(np.array(y_percent) * b_2):
            
            # Create plane
            plane_surface_name = f"plane_zx_{y_percent[idx]}"
            print(f"\nCreating plane surface '{plane_surface_name}' at y={round(y_loc)}...")
            self.solver.results.surfaces.plane_surface[plane_surface_name] = {"method": "zx-plane", 
                                                                              "y": y_loc}
            
            # Create iso-surface
            iso_surface_name = f"iso_surf_{iso_surf_field}_{iso_value}_at_y_{y_percent[idx]}"
            print(f"\nCreating iso-surface '{iso_surface_name}' for {iso_surf_field}={iso_value}...")
            self.solver.results.surfaces.iso_surface[iso_surface_name] = {
                "field": iso_surf_field, 
                "surface": [plane_surface_name], 
                "iso_value": [iso_value]
            }
                
            # Extract requested field variables
            field_vars_list = []
            for field_var in requested_field_vars:
                
                print(f"\nExtracting flow field data from iso-surface '{iso_surface_name}'...")
                flow_var_data = self.solver.fields.field_data.get_scalar_field_data(
                    field_name=field_var, 
                    surfaces=[iso_surface_name]
                )
                field_vars_list.append(np.array(flow_var_data[iso_surface_name]))
                
            flow_vars_array = np.array(field_vars_list)
            
            # Extract vertices
            vertices_data = self.solver.fields.field_data.get_surface_data(
                surfaces=[iso_surface_name],
                data_types=[SurfaceDataType.Vertices]
            )
            vertices_3d = np.array(vertices_data[iso_surface_name][SurfaceDataType.Vertices])
            
            points_2d = __extract_2d_coords(vertices_3d)
            perimeter, idx_order = self.__nearest_neighbor_perimeter_trace(points_2d)
            if resample == True:
                perimeter = self.__resample_airfoil_curve(perimeter, num_points)
            
            # Reorder extracted field vars so that they match the perimeter
            perimeter_list = []
            for field_var in flow_vars_array:
                field_var_ordered = field_var[idx_order]
                if resample == True:
                    field_var_ordered = self.__resample_ff_vars(field_var_ordered, num_points)
                perimeter_list.append(field_var_ordered)
            perimeter_array = np.array(perimeter_list)
            
            
            # Append to the results map the slice flow field variable along with the vertices coordinates
            results_map[y_percent[idx]] = {
                "iso_surface_name" : iso_surface_name, 
                "vertices_3d" : vertices_3d,
                "perimeter_2d" : perimeter,
                "flow_variables" : {requested_field_vars[i]:perimeter_array[i] for i in range(len(requested_field_vars))}
            }
        
        return results_map
    
    
    
    ############################# FUNCTION TO EXTRACT THE REQUESTED FLOW FIELD DATA PER SURFACE #############################
    def get_ff_vars_surf(self, b_2, 
                         y_percent=[0.2, 0.8], 
                         requested_field_vars=["skin-friction-coef", 
                                               "wall-shear", 
                                               "pressure"], 
                         resample=True,
                         sampling_method="interp",
                         num_points=1000):
        
        num_slices = len(y_percent)
        num_vars = len(requested_field_vars)
        
        vertices_all = np.zeros((num_slices, num_points, 3))
        ff_vars_all = np.zeros((num_slices, num_points, num_vars))
        
        surface_names = []
        
        # Create slice surfaces
        for idx, y_loc in enumerate(np.array(y_percent) * b_2):
            surface_name = f"plane_zx_{y_percent[idx]}"
            print(f"\nCreating plane surface '{surface_name}' at y={round(y_loc)}...")
            self.solver.results.surfaces.plane_surface[surface_name] = {
                "method": "zx-plane",
                "y": y_loc
            }
            surface_names.append(surface_name)
            
        # Get field values for all surfaces per variable
        field_data_dict = {}
        for var in requested_field_vars:
            field_data_dict[var] = self.solver.fields.field_data.get_scalar_field_data(
                field_name=var,
                surfaces=surface_names
            )
        
        # Process each slice
        for slice_idx, surface_name in enumerate(surface_names):
            
            # Extract 3D vertices
            vertices_data = self.solver.fields.field_data.get_surface_data(
                surfaces=[surface_name],
                data_types=[SurfaceDataType.Vertices]
            )
            vertices_3d = np.array(vertices_data[surface_name][SurfaceDataType.Vertices])
            
            # Stack all ff_vars for this surface
            field_vars_list = []
            for var in requested_field_vars:
                var_data = np.array(field_data_dict[var][surface_name])
                field_vars_list.append(var_data)
            flow_vars_array = np.stack(field_vars_list, axis=-1)  # shape: (M, V)
            
            # Resample
            if resample:
                
                if sampling_method == "interp":
                    # Interpolate vertices (column by column)
                    vertices_resampled = np.zeros((num_points, 3))
                    for i in range(3):
                        vertices_resampled[:, i] = self.__resample_ff_vars(vertices_3d[:, i], num_points)
                    
                    # Interpolate field variables (column by column)
                    ff_vars_resampled = np.zeros((num_points, num_vars))
                    for i in range(num_vars):
                        ff_vars_resampled[:, i] = self.__resample_ff_vars(flow_vars_array[:, i], num_points)
                
                elif sampling_method == "lhs":                
                    sampler = qmc.LatinHypercube(d=1)
                    lhs_samples = sampler.random(n=num_points)
                    lhs_indices = (lhs_samples * vertices_3d.shape[0]).astype(int).flatten()
                    
                    vertices_resampled = vertices_3d[lhs_indices]
                    ff_vars_resampled = flow_vars_array[lhs_indices]
                
                else:
                    raise ValueError(f"Unknown sampling method: '{sampling_method}'. Choose 'lhs' or 'interp'.")
            
            else:
                # No resampling: just take first N points (or all if fewer)
                lhs_indices = np.arange(min(num_points, vertices_3d.shape[0]))
                vertices_resampled = vertices_3d[lhs_indices]
                ff_vars_resampled = flow_vars_array[lhs_indices]
            
            # Store in 3D arrays
            vertices_all[slice_idx] = vertices_resampled
            ff_vars_all[slice_idx] = ff_vars_resampled
            
        return vertices_all, ff_vars_all
        
    
    
    ############################# FUNCTION TO EXTRACT THE REQUESTED FLOW FIELD DATA FROM THE WHOLE CV #############################
    def get_ff_vars_on_points(self, points, requested_fields=None):
        
        if requested_fields is None:
            requested_fields = ["pressure",
                                "dx-velocity-dx", "dx-velocity-dy", "dx-velocity-dz",
                                "dy-velocity-dx", "dy-velocity-dy", "dy-velocity-dz",
                                "dz-velocity-dx", "dz-velocity-dy", "dz-velocity-dz"]
        
        point_names = []
        for i, (x, y, z) in enumerate(points):
            surf_name = f"sample_pt_{i}"
            self.solver.results.surfaces.point_surface.create(surf_name)
            self.solver.results.surfaces.point_surface[surf_name].point = [x, y, z]
            point_names.append(surf_name)
        
        results = {}
        for field in requested_fields:
            data = self.solver.fields.field_data.get_scalar_field_data(field_name=field, 
                                                                       surfaces=point_names, 
                                                                       node_value=True)
            results[field] = [data[surf][0] for surf in point_names]
        
        df = pd.DataFrame(points, columns=["x", "y", "z"])
        for field in results:
            df[field] = results[field]
        
        return df
    
    
    
    ############################# FUNCTION TO EXTRACT THE REQUESTED FLOW FIELD DATA FROM A PID #############################
    def get_ff_vars_pid(self, pid, requested_fields=None):

        if requested_fields is None:
            requested_fields = ["pressure"]
        
        vertices_request = SurfaceFieldDataRequest(
            surfaces=[pid], 
            data_types=[SurfaceDataType.Vertices]
        )
        vertices_data = self.solver.fields.field_data.get_field_data(vertices_request)
        
        all_field_data = {}
        for requested_field in requested_fields:
            field_request = ScalarFieldDataRequest(field_name=requested_field, surfaces=[pid])
            field_data = self.solver.fields.field_data.get_field_data(field_request)
            
            all_field_data[requested_field] = field_data[pid]
        
        return vertices_data[pid].vertices, all_field_data
    
    
    
    def shut_down(self):
        try:
            self.solver.exit()
            print('a')
        except Exception:
            self.solver.tui.exit()
            print('b')
        except Exception:
            self.solver.__exit__()
            print('c')
        except Exception:
            self.solver.tui.file.close_without_save()
            print('d')
        except Exception:
            print("Forcefully shutting down Fluent via the Operating System...")
            if os.name == 'nt':  # For Windows
                # /F means "Force", /IM means "Image Name" (the executable)
                subprocess.run(["taskkill", "/F", "/IM", "fluent.exe"], capture_output=True)
                subprocess.run(["taskkill", "/F", "/IM", "fl_mpi*.exe"], capture_output=True)  # Kills parallel nodes
                subprocess.run(["taskkill", "/F", "/IM", "cx*.exe"], capture_output=True)      # Kills the Cortex process

