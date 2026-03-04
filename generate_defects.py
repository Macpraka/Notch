import cv2
import numpy as np
import random
import os

class MicroEdgeDefectGenerator:
    def __init__(self, width=640, height=480, config=None):
        self.width = width
        self.height = height
        # 預設配置，可自訂
        self.config = config if config else {
            'base_gray': 250,      # 背景灰階值 (0-255)
            'edge_gray': 5,       # 邊緣/工件灰階值
            'blur_kernel': (3, 3), # 模擬光學模糊 (需為奇數)
            'noise_level': 2,     # 高斯雜訊強度
            'num_defects_range': (2, 4), # 瑕疵數量範圍
            'defect_size_range': (8, 20)  # 瑕疵像素大小範圍
        }

    def _add_gaussian_noise(self, image):
        """加入高斯雜訊，模擬相機感光元件熱噪點"""
        h, w = image.shape
        mean = 0
        sigma = self.config['noise_level']
        gauss = np.random.normal(mean, sigma, (h, w))
        noisy_image = image + gauss
        # 確保數值在 0-255 之間
        return np.clip(noisy_image, 0, 255).astype(np.uint8)

    def generate(self):
        """生成一張帶有隨機邊緣瑕疵的微觀影像"""
        # 1. 建立完美的階梯邊緣 (上半白，下半黑)
        img = np.full((self.height, self.width), self.config['base_gray'], dtype=np.uint8)
        img[self.height//2:, :] = self.config['edge_gray']
        
        # 2. 隨機產生瑕疵
        num_defects = random.randint(*self.config['num_defects_range'])
        
        for _ in range(num_defects):
            # 隨機位置 (X在邊緣線附近)
            x = random.randint(self.width//10, self.width*9//10)
            y_center = self.height // 2
            
            # 隨機大小
            size_x = random.randint(*self.config['defect_size_range'])
            size_y = random.randint(*self.config['defect_size_range']) // 2 + 2 # 稍微扁平
            
            # 隨機決定瑕疵類型
            defect_type = random.choice(['nick', 'burr', 'scratch'])
            
            if defect_type == 'nick':
                # 缺口 (在工件區域挖背景色的塊)
                cv2.ellipse(img, (x, y_center), (size_x, size_y), 
                            random.randint(-15, 15), 0, 360, self.config['base_gray'], -1)
            elif defect_type == 'burr':
                # 毛刺 (在背景區域長工件色的塊)
                cv2.ellipse(img, (x, y_center), (size_x, size_y), 
                            random.randint(-15, 15), 0, 360, self.config['edge_gray'], -1)
            elif defect_type == 'scratch':
                # 微觀刮痕 (細長的不規則線條)
                length = size_x * 2
                angle = random.uniform(-20, 20)
                end_x = int(x + length * np.cos(np.radians(angle)))
                end_y = int(y_center + length * np.sin(np.radians(angle)))
                thickness = random.randint(1, 3)
                color = self.config['base_gray'] if y_center > self.height//2 else self.config['edge_gray']
                cv2.line(img, (x, y_center), (end_x, end_y), color, thickness)
            
        # 3. 模擬微觀成像 (關鍵步驟)
        # 3.1 光學模糊
        img_processed = cv2.GaussianBlur(img, self.config['blur_kernel'], 0)
        # 3.2 感光雜訊
        img_processed = self._add_gaussian_noise(img_processed)
        
        return img_processed

if __name__ == "__main__":
    # 範例：生成 5 張練習圖
    generator = MicroEdgeDefectGenerator()
    output_dir = 'defect_samples'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for i in range(5):
        img = generator.generate()
        filename = f"{output_dir}/defect_{i+1:03d}.png"
        cv2.imwrite(filename, img)
        print(f"Generated: {filename}")