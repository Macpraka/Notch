import numpy as np
import cv2
import os

def generate_wafer_with_custom_defects(target_drive_path=r'E:/wafer_samples_v8'):
    if not os.path.exists(target_drive_path):
        os.makedirs(target_drive_path)

    # ==========================================
    # --- 模組化參數調整區 (可根據需求隨機或固定) ---
    # ==========================================
    num_images = 120
    img_w, img_h = 640, 480
    R = 3000                
    rot_center = (320, -2700) 
    
    # 1. Notch 參數
    notch_cfg = {
        'width_arc': 0.015,
        'depth': 35,
        'smoothness': 1.1
    }

    # 2. Chipping (崩角) 模組參數 - 向上凹陷
    chip_cfg = {
        'prob': 0.25,          # 出現機率
        'width_range': (5, 20), # 寬度範圍 (pixel)
        'depth_range': (5, 20)  # 深度範圍 (pixel)
    }

    # 3. Burr (毛刺) 模組參數 - 向下長出
    burr_cfg = {
        'prob': 0.20,          # 出現機率
        'width_range': (10, 20),  # 毛刺底座寬度 (pixel)
        'height_range': (5, 15),# 毛刺長度 (pixel)
        'density': 0.5         # 毛刺內部點的尖銳程度機率
    }

    # ==========================================

    random_notch_idx = np.random.randint(1, num_images)
    notch_global_angle = (2 * np.pi / num_images) * random_notch_idx 

    print(f"正在產出 120 張影像... Notch 位於第 {random_notch_idx} 張")

    for i in range(num_images):
        current_rotation = (2 * np.pi / num_images) * i
        wafer_center_x = rot_center[0] + 60 * np.cos(current_rotation + np.pi/4)
        wafer_center_y = rot_center[1] + 60 * np.sin(current_rotation + np.pi/4)
        
        img = np.zeros((img_h, img_w), dtype=np.uint8)
        
        # 隨機決定本張圖的瑕疵特徵
        has_chip = np.random.random() < chip_cfg['prob']
        has_burr = np.random.random() < burr_cfg['prob']
        
        c_x = np.random.randint(100, 540)
        c_w = np.random.randint(*chip_cfg['width_range'])
        c_d = np.random.randint(*chip_cfg['depth_range'])
        
        b_x = np.random.randint(100, 540)
        b_w = np.random.randint(*burr_cfg['width_range'])
        b_h = np.random.randint(*burr_cfg['height_range'])

        pts = []
        for x in range(img_w):
            pixel_angle = (2 * np.pi / num_images) * ((x - img_w//2) / img_w)
            local_angle = current_rotation + pixel_angle
            
            delta_x_sq = (x - wafer_center_x)**2
            if delta_x_sq < R**2:
                # 基礎圓弧高度
                y_val = wafer_center_y + np.sqrt(R**2 - delta_x_sq)
                
                # A. Notch 處理
                angle_diff = (local_angle - notch_global_angle + np.pi) % (2 * np.pi) - np.pi
                rel_pos = (abs(angle_diff) - (notch_cfg['width_arc'] / 2)) * (1000 / notch_cfg['smoothness'])
                drop_factor = 1.0 / (1.0 + np.exp(-rel_pos))
                y_val -= (notch_cfg['depth'] * (1.0 - drop_factor))
                
                # B. Chipping 模組 (向上凹陷)
                if has_chip and abs(x - c_x) < c_w:
                    # 使用拋物線模型控制寬度與深度的分佈
                    ratio = 1 - (abs(x - c_x) / c_w)**2
                    y_val -= (c_d * ratio) # 向上縮減黑色區域
                
                # C. Burr 模組 (向下長出)
                if has_burr and abs(x - b_x) < b_w:
                    # 模擬不規則長出的尖刺感
                    if np.random.random() < burr_cfg['density']:
                        ratio = 1 - (abs(x - b_x) / b_w)**2
                        y_val += (b_h * ratio * np.random.uniform(0.8, 1.5)) # 向下長出進入白色區

                final_y = int(y_val + np.random.normal(0, 0.2))
                pts.append([x, final_y])

        if pts:
            edge_pts = np.array(pts, dtype=np.int32)
            poly_pts = np.vstack([edge_pts, [img_w-1, img_h-1], [0, img_h-1]])
            cv2.fillPoly(img, [poly_pts], 255) # 填滿白色背景

        cv2.imwrite(os.path.join(target_drive_path, f"wafer_step_{i:03d}.png"), img)
        if i % 40 == 0: print(f"進度: {i}/120")

    print(f"\n[完成] 參數化瑕疵影像已生成！")

if __name__ == "__main__":
    generate_wafer_with_custom_defects()