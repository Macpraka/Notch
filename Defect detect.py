import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

def plot_diagnostic_wave(edge_points, slope, intercept, image_path, output_path, threshold):
    """ 生成一維投影波形圖，對比實測點與理論直線的偏差 """
    x_coords = edge_points[:, 0]
    actual_y = edge_points[:, 1]
    theory_y = slope * x_coords + intercept
    deviation = actual_y - theory_y # 偏差值
    
    plt.figure(figsize=(12, 7))
    
    # 視窗 1：原始 Y 座標對比
    plt.subplot(2, 1, 1)
    plt.plot(x_coords, actual_y, 'b.', label='Actual Edge', markersize=3)
    plt.plot(x_coords, theory_y, 'g-', label='Ideal Line', linewidth=2)
    plt.title(f"Diagnostic Profile: {os.path.basename(image_path)}")
    plt.ylabel("Y Position (Pixels)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 視窗 2：偏差波形圖 (讓瑕疵一眼看出的關鍵)
    plt.subplot(2, 1, 2)
    plt.plot(x_coords, deviation, 'r-', linewidth=1)
    plt.axhline(y=0, color='black', linestyle='--')
    # 畫出正負門檻線
    plt.axhline(y=threshold, color='orange', linestyle=':', label=f'Threshold ({threshold}px)')
    plt.axhline(y=-threshold, color='orange', linestyle=':')
    
    # 填滿超過門檻的區域，使其顯眼
    plt.fill_between(x_coords, deviation, where=(np.abs(deviation) > threshold), 
                     color='red', alpha=0.3, label='Defect Zone')
    
    plt.title("Deviation Waveform (Distance from Ideal Line)")
    plt.xlabel("X Position (Pixels)")
    plt.ylabel("Delta Y (Pixels)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def detect_and_annotate_defects(image_path, result_img_path, wave_plot_path, config=None):
    cfg = config if config else {
        'num_calipers': 300,          # 增加採樣密度，波形會更細緻
        'derivative_threshold': 50,
        'defect_threshold_px': 5,   # 判定瑕疵的像素門檻
    }

    # 1. 讀取與預處理 (背光模式優化)
    raw_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if raw_img is None: return
    h, w = raw_img.shape
    
    # 強力去噪與二值化
    denoised = cv2.medianBlur(raw_img, 5)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    annotated_img = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2BGR)
    
    # 2. 一維掃描線提取邊緣點
    step_x = w // (cfg['num_calipers'] + 1)
    edge_points = []
    avg_width = 3 

    for i in range(1, cfg['num_calipers'] + 1):
        x_c = i * step_x
        x_s, x_e = max(0, x_c-avg_width), min(w, x_c+avg_width+1)
        profile = np.mean(binary[:, x_s:x_e], axis=1).astype(np.float32)
        
        derivative = np.diff(profile)
        search_roi = slice(int(h*0.05), int(h*0.95))
        derivative_roi = derivative[search_roi]
        
        if len(derivative_roi) == 0: continue
            
        max_grad_idx = np.argmax(np.abs(derivative_roi)) + int(h*0.05)
        if np.abs(derivative[max_grad_idx]) > cfg['derivative_threshold']:
            edge_points.append((x_c, max_grad_idx))
            cv2.circle(annotated_img, (x_c, max_grad_idx), 1, (255, 0, 0), -1)
            
    if len(edge_points) < 10:
        print(f"Skipped {image_path}: Not enough edge points.")
        return

    # 3. 直線擬合 (建立參考標準)
    pts_arr = np.array(edge_points)
    vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_L2, 0, 0.01, 0.01)
    slope = float(vy[0] / vx[0])
    intercept = float(y0[0] - slope * x0[0])
    
    # 畫出理論綠線
    cv2.line(annotated_img, (0, int(intercept)), (w, int(slope*w + intercept)), (0, 255, 0), 1)

    # 4. 瑕疵判定與標註 (確保計數正確)
    defects_found = 0
    last_defect_x = -100
    
    for pt in pts_arr:
        # 計算點到直線的垂直距離
        dist = np.abs(slope * pt[0] - pt[1] + intercept) / np.sqrt(slope**2 + 1)
        
        if dist > cfg['defect_threshold_px']:
            # 只有當點距離上一個標註點夠遠，才算是一個新的瑕疵群聚
            if np.abs(pt[0] - last_defect_x) > 15: 
                cv2.circle(annotated_img, (pt[0], pt[1]), 12, (0, 0, 255), 2)
                defects_found += 1 # 確保計數器累加
                last_defect_x = pt[0]

    # 5. 生成一維分析波形圖 (Diagnostic View)
    plot_diagnostic_wave(pts_arr, slope, intercept, image_path, wave_plot_path, cfg['defect_threshold_px'])
    
    # 6. 儲存結果與判定輸出
    cv2.putText(annotated_img, f"Defects: {defects_found}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(result_img_path, annotated_img)
    print(f"Processed: {os.path.basename(image_path)}, Defects: {defects_found}")

if __name__ == "__main__":
    input_dir = 'defect_samples'
    output_dir = 'defect_results'
    if not os.path.exists(output_dir): os.makedirs(output_dir)
        
    image_files = glob.glob(f"{input_dir}/*.png")
    for img_path in image_files:
        base = os.path.basename(img_path)
        res_p = f"{output_dir}/result_{base}"
        wav_p = f"{output_dir}/waveform_{base}"
        detect_and_annotate_defects(img_path, res_p, wav_p)