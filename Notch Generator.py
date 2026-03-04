import numpy as np
import cv2
import os

def generate_wafer_with_R_corner(target_drive_path=r'E:/wafer_samples'):
    if not os.path.exists(target_drive_path):
        os.makedirs(target_drive_path)

    # --- 參數設定 ---
    num_images = 120
    img_w, img_h = 640, 480
    R = 3000                
    rot_center_x, rot_center_y = 320, -2700 
    offset_dist = 60        
    offset_angle_init = np.pi / 4 
    
    # 隨機產生 Notch 位置
    random_notch_idx = np.random.randint(1, num_images)
    notch_global_angle = (2 * np.pi / num_images) * random_notch_idx 
    
    # Notch 形狀參數
    notch_width_arc = 0.015  # 控制 Notch 的總寬度
    notch_depth_px = 35      # 凹陷深度
    smoothness = 1.1        # 【關鍵】數值越大，紅圈處的 R 角越圓滑
    
    print(f"開始生成 120 張影像，Notch 隨機設在第 {random_notch_idx} 張附近...")

    for i in range(num_images):
        current_rotation = (2 * np.pi / num_images) * i
        wafer_center_x = rot_center_x + offset_dist * np.cos(current_rotation + offset_angle_init)
        wafer_center_y = rot_center_y + offset_dist * np.sin(current_rotation + offset_angle_init)
        
        img = np.zeros((img_h, img_w), dtype=np.uint8)
        pts = []
        
        for x in range(img_w):
            # 角度計算
            pixel_to_angle = (2 * np.pi / num_images) * ((x - img_w//2) / img_w)
            local_angle = current_rotation + pixel_to_angle
            
            delta_x_sq = (x - wafer_center_x)**2
            if delta_x_sq < R**2:
                # 基礎圓弧 Y
                y_val = wafer_center_y + np.sqrt(R**2 - delta_x_sq)
                
                # --- Sigmoid 型 Notch 邏輯 (自帶轉角 R 角) ---
                angle_diff = (local_angle - notch_global_angle + np.pi) % (2 * np.pi) - np.pi
                
                # 將角度差異轉換為相對位置，並透過 sigmoid 創造平滑轉折
                # rel_pos 控制 x 軸縮放
                rel_pos = (abs(angle_diff) - (notch_width_arc / 2)) * (1000 / smoothness)
                
                # Sigmoid 函數：1 / (1 + exp(-x))
                # 這會產生一個從 0 平滑過渡到 1 的階梯
                drop_factor = 1.0 / (1.0 + np.exp(-rel_pos))
                
                # 扣除深度：當接近中心時 drop_factor 接近 0，遠離時接近 1
                actual_y = y_val - (notch_depth_px * (1.0 - drop_factor))
                
                # 加入微小噪點
                final_y = int(actual_y + np.random.normal(0, 0.2))
                pts.append([x, final_y])

        if pts:
            edge_pts = np.array(pts, dtype=np.int32)
            # 封閉多邊形（填滿圓弧下方）
            poly_pts = np.vstack([edge_pts, [img_w-1, img_h-1], [0, img_h-1]])
            cv2.fillPoly(img, [poly_pts], 255)

        # 儲存
        fname = f"wafer_step_{i:03d}.png"
        cv2.imwrite(os.path.join(target_drive_path, fname), img)
        
        if i % 30 == 0:
            print(f"進度: {i}/120...")

    print(f"\n[完成] 120 張影像已生成至 {target_drive_path}")
    print(f"Notch 出現在第 {random_notch_idx} 張。")

if __name__ == "__main__":
    generate_wafer_with_R_corner()