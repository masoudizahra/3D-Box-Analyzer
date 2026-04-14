import open3d as o3d
import numpy as np
import os

# --- Configuration & Constants ---
DEVELOPER = "Zahra Masoudi"  # <-- Replace with your actual name
HEIGHT_THRESHOLD = 185.0  # Maximum acceptable height in mm

print(f"--- 3D Object Fitment Analyzer v2.1 ---")
print(f"Researcher: {DEVELOPER}")
print(f"Limit: {HEIGHT_THRESHOLD}mm\n")

def generate_test_scene():
    """Generates a synthetic 3D point cloud for system validation."""
    # Create a base container (Box)
    container = o3d.geometry.TriangleMesh.create_box(width=200, height=200, depth=150)
    pcd = container.sample_points_uniformly(number_of_points=5000)
    
    # Create an overlapping object (Sphere) to simulate NG status
    object_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=65)
    object_mesh.translate([100, 100, 170]) 
    pcd_obj = object_mesh.sample_points_uniformly(number_of_points=2500)
    
    return pcd + pcd_obj

def execute_pipeline(pcd):
    """
    Processing Pipeline:
    1. Statistical Outlier Removal (Denoising)
    2. RANSAC Plane Segmentation (Ground Detection)
    3. Spatial Height Analysis
    """
    
    # Step 1: Denoising
    # Removes noise points that could affect measurement accuracy
    pcd_filtered, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=1.5)
    
    # Step 2: Base Plane Detection
    # RANSAC identifies the floor to establish a reference coordinate
    _, inliers = pcd_filtered.segment_plane(distance_threshold=10, ransac_n=3, num_iterations=1000)
    
    # Step 3: Global Height Calculation
    points = np.asarray(pcd_filtered.points)
    z_coords = points[:, 2]
    z_min, z_max = np.min(z_coords), np.max(z_coords)
    actual_height = z_max - z_min
    
    # Step 4: Decision Logic and Visualization
    if actual_height > HEIGHT_THRESHOLD:
        status = "STATUS: NG (OUT OF BOUNDS)"
        # Color points above threshold in RED for visual warning
        colors = np.zeros((len(points), 3))
        for i, p in enumerate(points):
            colors[i] = [1, 0, 0] if (p[2] - z_min) > HEIGHT_THRESHOLD else [0.5, 0.5, 0.5]
        pcd_filtered.colors = o3d.utility.Vector3dVector(colors)
    else:
        status = "STATUS: OK (FIT)"
        pcd_filtered.paint_uniform_color([0, 0.8, 0]) # Green for safe
        
    print(f"Calculated Height: {actual_height:.2f}mm")
    print(f"Decision: {status}")
    
    o3d.visualization.draw_geometries([pcd_filtered], window_name=status)

if __name__ == "__main__":
    try:
        # Running system with synthetic data
        test_pcd = generate_test_scene()
        execute_pipeline(test_pcd)
    except Exception as e:
        print(f"Execution Error: {e}")
