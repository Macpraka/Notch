import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def plot_diagnostic_wave(edge_points, global_slope, intercept, image_path, output_path, threshold_deg=5):
    """ 優化版：平滑化邊緣座標，使波形圓滑化 """
    x_coords = edge_points[:, 0]
    y_coords = edge_points[:, 1]
    
    # --- 新增：平滑化處理 ---
    # sigma 越大越圓滑，建議設在 2-5 之間
    # 這能濾除像素級的鋸齒，讓 chipping 呈現出平滑的凹陷曲線
    smooth_y = gaussian_filter1d(y_coords, sigma=3)
    
    # 1. 使用平滑後的數據計算局部角度
    dy = np.diff(smooth_y)
    dx = np.diff(x_coords)
    local_angles = np.rad2deg(np.arctan2(dy, dx + 1e-6))
    global_angle = np.rad2deg(np.arctan(global_slope))
    
    # 2. 計算角度偏差並補齊長度
    angle_deviation = local_angles - global_angle
    angle_deviation = np.append(angle_deviation, angle_deviation[-1])

    plt.figure(figsize=(12, 8))
    
    # 視窗 1
    plt.subplot(2, 1, 1)
    plt.plot(x_coords, y_coords, 'b.', markersize=2, alpha=0.3, label='Raw Points')
    plt.plot(x_coords, smooth_y, 'r-', linewidth=1, label='Smoothed Edge') # 畫出平滑後的曲線
    theory_y = global_slope * x_coords + intercept
    plt.plot(x_coords, theory_y, 'g-', label='Reference Line')
    plt.title(f"Smoothed Slope Analysis: {os.path.basename(image_path)}")
    plt.gca().invert_yaxis()
    plt.legend()

    # 視窗 2：圓滑後的波形圖
    plt.subplot(2, 1, 2)
    # 使用 cubic 插值或是直接畫線，波形會呈現正弦波特徵
    plt.plot(x_coords, angle_deviation, 'm-', linewidth=1.5, label='Smoothed Angular Deviation')
    plt.axhline(y=0, color='black', linestyle='--')
    plt.axhline(y=threshold_deg, color='orange', linestyle=':', label='Threshold')
    plt.axhline(y=-threshold_deg, color='orange', linestyle=':')
    
    plt.fill_between(x_coords, angle_deviation, where=(np.abs(angle_deviation) > threshold_deg), 
                     color='red', alpha=0.3)
    
    plt.title("Rounded Angular Deviation Waveform")
    plt.xlabel("X Position (Pixels)")
    plt.ylabel("Angle Delta (Degrees)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def detect_and_annotate_defects(image_path, result_img_path, wave_plot_path, config=None):
    cfg = config if config else {
        'num_calipers': 500,
        'angle_threshold': 5.0,     # 角度門檻 (度)
        'dist_threshold_px': 3.5,   # 距離門檻 (像素)
    }

    # 1. 讀取影像 (支援中文)
    img_array = np.fromfile(image_path, np.uint8)
    raw_img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    if raw_img is None: return
    h, w = raw_img.shape
    
    # 2. 預處理
    denoised = cv2.medianBlur(raw_img, 3)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 閉運算減少邊緣噪點
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))

    # 3. 提取邊緣 (避開左右 2% 避免誤判)
    edge_points = []
    x_range = np.linspace(int(w*0.02), int(w*0.98), cfg['num_calipers'], dtype=int)
    
    for x_c in x_range:
        profile = binary[:, x_c]
        derivative = np.abs(np.diff(profile.astype(np.float32)))
        search_roi = slice(int(h*0.1), int(h*0.9))
        if np.max(derivative[search_roi]) > 0:
            max_grad_idx = np.argmax(derivative[search_roi]) + int(h*0.1)
            edge_points.append((x_c, max_grad_idx))

    if len(edge_points) < 10: return
    pts_arr = np.array(edge_points).astype(np.float32)

    # 4. 直線擬合
    vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01)
    slope = float(vy[0] / (vx[0] + 1e-9))
    intercept = float(y0[0] - slope * x0[0])

    # 5. 計算偏差與判定 (整合邏輯)
    dy = np.diff(pts_arr[:, 1])
    dx = np.diff(pts_arr[:, 0])
    local_angles = np.rad2deg(np.arctan2(dy, dx + 1e-6))
    global_angle = np.rad2deg(np.arctan(slope))
    
    annotated_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)
    defects_found = 0
    last_defect_x = -100

    for i in range(len(pts_arr)):
        pt = pts_arr[i]
        # 距離偏差
        dist = np.abs(slope * pt[0] - pt[1] + intercept) / np.sqrt(slope**2 + 1)
        # 角度偏差 (補齊長度)
        angle_dev = np.abs(local_angles[min(i, len(local_angles)-1)] - global_angle)

        # 只要有一項超標就判定為瑕疵
        if dist > cfg['dist_threshold_px'] or angle_dev > cfg['angle_threshold']:
            if np.abs(pt[0] - last_defect_x) > 20: 
                cv2.circle(annotated_img, (int(pt[0]), int(pt[1])), 18, (0, 0, 255), 2)
                defects_found += 1
                last_defect_x = pt[0]

    # 繪製參考綠線
    cv2.line(annotated_img, (0, int(intercept)), (w, int(slope*w + intercept)), (0, 255, 0), 2)

    # 6. 生成圖表與存檔
    plot_diagnostic_wave(pts_arr, slope, intercept, image_path, wave_plot_path, cfg['angle_threshold'])
    
    cv2.putText(annotated_img, f"Defects: {defects_found}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    
    res, img_encode = cv2.imencode('.png', annotated_img)
    if res:
        img_encode.tofile(result_img_path)
    
    print(f"Success: {os.path.basename(image_path)} -> Defects: {defects_found}")

if __name__ == "__main__":
    base_path = r'E:\Defect相關' # 請確認資料夾路徑正確
    input_dir = os.path.join(base_path, 'defect_samples')
    output_dir = os.path.join(base_path, 'defect_results')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    all_files = glob.glob(os.path.join(input_dir, "*.[pP][nN][gG]"))
    image_files = sorted(list(set(all_files)))
    
    print(f"--- Start Processing ---")
    for img_path in image_files:
        name = os.path.basename(img_path)
        detect_and_annotate_defects(img_path, os.path.join(output_dir, f"result_{name}"), os.path.join(output_dir, f"waveform_{name}"))
    print(f"--- All Done ---")
