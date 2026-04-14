import open3d as o3d
import numpy as np
import os

# --- Personal Settings ---
DEVELOPER = "Zahra Masoudi"  # نام خودت را اینجا بنویس
LIMIT_HEIGHT = 185.0     # آستانه مجاز ارتفاع (میلی‌متر)

print(f"--- 3D Scan Inspection System v2.1 ---")
print(f"Developer: {DEVELOPER}")
print(f"Threshold Level: {LIMIT_HEIGHT}mm\n")

def generate_sample_data():
    """Creates a 3D box and an object if no local files are found."""
    print("No local .ply files found. Generating a synthetic 3D test case for demonstration...")
    # ایجاد یک جعبه فرضی
    mesh_box = o3d.geometry.TriangleMesh.create_box(width=200, height=200, depth=150)
    pcd = mesh_box.sample_points_uniformly(number_of_points=5000)
    
    # ایجاد یک شیء فرضی که کمی بلندتر از حد مجاز است
    mesh_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=65)
    mesh_sphere.translate([100, 100, 170]) # قرار دادن شیء در بالای جعبه
    pcd_obj = mesh_sphere.sample_points_uniformly(number_of_points=2500)
    
    return pcd + pcd_obj

def run_analysis(pcd):
    """Main processing function: Denoising, Ground Detection, and Height Analysis."""
    # ۱. حذف نویز (Denoising)
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=1.5)
    
    # ۲. تشخیص سطح کف (Ground Detection)
    # استفاده از الگوریتم RANSAC برای پیدا کردن صفحه تخت
    plane_model, inliers = pcd_clean.segment_plane(distance_threshold=10, ransac_n=3, num_iterations=1000)
    
    # ۳. محاسبه ارتفاع (Height Measurement)
    points = np.asarray(pcd_clean.points)
    z_values = points[:, 2]
    min_z = np.min(z_values)
    max_z = np.max(z_values)
    total_height = max_z - min_z
    
    # ۴. تحلیل نتیجه و رنگ‌آمیزی
    if total_height > LIMIT_HEIGHT:
        result_text = "STATUS: NG (Exceeds Limit)"
        # رنگ کردن نقاطی که از حد مجاز بالاتر هستند به رنگ قرمز
        colors = np.zeros((len(points), 3))
        for i, p in enumerate(points):
            # اگر ارتفاع نقطه از کف بیشتر از حد مجاز باشد: قرمز، در غیر این صورت: سبز
            if (p[2] - min_z) > LIMIT_HEIGHT:
                colors[i] = [1, 0, 0] # Red
            else:
                colors[i] = [0, 0.7, 0] # Green
        pcd_clean.colors = o3d.utility.Vector3dVector(colors)
    else:
        result_text = "STATUS: OK (Within Limit)"
        pcd_clean.paint_uniform_color([0, 0.8, 0]) # یکدست سبز
        
    print(f"Measured Object Height: {total_height:.2f}mm")
    print(f"Final Conclusion: {result_text}")
    print("\nClose the 3D window to finish.")
    
    # نمایش نتیجه به صورت سه بعدی
    o3d.visualization.draw_geometries([pcd_clean], window_name=f"Result: {result_text}")

# شروع برنامه
if __name__ == "__main__":
    try:
        # در این نسخه، برنامه یک داده مجازی می‌سازد تا قابلیت‌های کد را نشان دهد
        test_data = generate_sample_data()
        run_analysis(test_data)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
