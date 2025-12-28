import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from collections import defaultdict

class ShelfDetector:
    def __init__(self, vertical_angle_thresh=15, horizontal_angle_thresh=15,
                 min_vertical_length=0, min_horizontal_length=0):
        """
        货架结构检测器
        
        参数:
            vertical_angle_thresh: 垂直角度阈值（度）
            horizontal_angle_thresh: 水平角度阈值（度）
            min_vertical_length: 最小垂直长度
            min_horizontal_length: 最小水平长度
        """
        self.v_angle_thresh = vertical_angle_thresh
        self.h_angle_thresh = horizontal_angle_thresh
        self.min_v_len = min_vertical_length
        self.min_h_len = min_horizontal_length
        
    def detect_lines(self, image_path):
        """检测图像中的直线"""
        # 读取图像
        self.img = cv2.imread(image_path)
        if self.img is None:
            raise ValueError(f"无法读取图像: {image_path}")
            
        self.height, self.width = self.img.shape[:2]
        hsv=cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
            # 蓝色范围（需要根据实际图像调整）
        lower_blue1 = np.array([100, 50, 100])    # 深蓝色
        upper_blue1 = np.array([130, 255, 255])  # 浅蓝色
        
        # 橙色范围（需要根据实际图像调整）
        lower_orange1 = np.array([0, 100, 0])    # 偏红的橙色
        upper_orange1 = np.array([10, 255, 500])
        
        # # 3. 创建蓝色和橙色掩码
        # mask_blue = cv2.inRange(hsv, lower_blue1, upper_blue1)
        # mask_orange = cv2.inRange(hsv, lower_orange1, upper_orange1)
        # mask_combined = cv2.bitwise_or(mask_blue, mask_orange)
        # kernel = np.ones((5, 5), np.uint8)
        # mask_cleaned = cv2.morphologyEx(mask_combined, cv2.MORPH_CLOSE, kernel)  # 闭运算：填充小孔
        # mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)   # 开运算：去除噪点
        # color_filtered = cv2.bitwise_and(self.img, self.img, mask=mask_cleaned)
        # color_filtered_BGR=cv2.cvtColor(color_filtered,cv2.COLOR_HSV2BGR)

        #         # 3. 创建蓝色和橙色掩码
        mask_blue = cv2.inRange(hsv, lower_blue1, upper_blue1)
        mask_orange = cv2.inRange(hsv, lower_orange1, upper_orange1)
        
        kernel = np.ones((5, 5), np.uint8)

        mask_cleaned_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_CLOSE, kernel)  # 闭运算：填充小孔
        mask_cleaned_orange = cv2.morphologyEx(mask_cleaned_orange, cv2.MORPH_OPEN, kernel)
    
        mask_cleaned_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)  # 闭运算：填充小孔
        mask_cleaned_blue = cv2.morphologyEx(mask_cleaned_blue, cv2.MORPH_OPEN, kernel)
        
        color_filtered_orange = cv2.bitwise_and(self.img, self.img, mask=mask_cleaned_orange)
        color_filtered_blue = cv2.bitwise_and(self.img, self.img, mask=mask_cleaned_blue)

    
    

        # 转换为灰度图
        gray_orange = cv2.cvtColor(color_filtered_orange, cv2.COLOR_BGR2GRAY)
        gray_blue = cv2.cvtColor(color_filtered_blue, cv2.COLOR_BGR2GRAY)
        # plt.imshow(color_filtered_orange)
        # plt.show()
        # 图像预处理
       
        
        # 边缘检测
        edges_blue = cv2.Canny(gray_blue, 50, 150)
        edges_orange = cv2.Canny(gray_orange, 50, 150)
   
        # 霍夫变换检测直线
        o_lines = cv2.HoughLinesP(edges_orange,
                                rho=1,
                                theta=np.pi/180,
                                threshold=30,
                                minLineLength=10,
                                maxLineGap=10)
        b_lines = cv2.HoughLinesP(edges_blue,
                        rho=1,
                        theta=np.pi/180,
                        threshold=30,
                        minLineLength=10,
                        maxLineGap=10)
        img_with_lines = self.img.copy()
        for line in o_lines:
            x1, y1, x2, y2 = line[0]
            # 用红色绘制直线，线宽2
            cv2.line(img_with_lines, (x1, y1), (x2, y2), (0, 0, 255), 2)
        plt.figure(figsize=(15, 5))
    
        plt.subplot(131)
        plt.imshow(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
        plt.title('原始图像')
        plt.axis('off')
        
        plt.subplot(132)
        plt.imshow(edges_orange, cmap='gray')
        plt.title('边缘检测结果')
        plt.axis('off')
        
        plt.subplot(133)
        plt.imshow(cv2.cvtColor(img_with_lines, cv2.COLOR_BGR2RGB))
        plt.title(f'检测到 {len(o_lines) if o_lines is not None else 0} 条直线')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        if o_lines is None and b_lines is None:
            print("未检测到直线")
            return [], []
        hl = self._classify_lines(lines=o_lines,h=True)
        vl = self._classify_lines(lines=b_lines,v=True)
        
        return vl, hl,edges_blue

    
    def _classify_lines(self, lines, h=False, v=False):
        """分类直线为垂直和水平"""
        vertical_lines = []
        horizontal_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # 计算角度和长度
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            # 标准化角度到[-90, 90)
            if angle < -45:
                angle += 180
            elif angle >= 135:
                angle -= 180
            
            # 垂直直线（立柱）
            if abs(abs(angle) - 90) < self.v_angle_thresh and v:
                if length > self.min_v_len:
                    # 计算中点x坐标，用于后续聚类
                    mid_x = (x1 + x2) // 2
                    vertical_lines.append({
                        'points': (x1, y1, x2, y2),
                        'angle': angle,
                        'length': length,
                        'mid_x': mid_x,
                        'bottomy': min(y1, y2),
                        'topy': max(y1, y2)
                    })
                continue

            
            # 水平直线（横梁/层板）
            elif h:
                if length > self.min_h_len:
                    # 计算中点y坐标，用于确定层高
                    mid_y = (y1 + y2) // 2
                    horizontal_lines.append({
                        'points': (x1, y1, x2, y2),
                        'angle': angle,
                        'length': length,
                        'mid_y': mid_y,
                        'left_x': min(x1, x2),
                        'right_x': max(x1, x2),
                        'topy':max(y1, y2),
                        'bottomy': min(y1, y2),
                    })
                continue
        if v:
            return vertical_lines
        if h:
            return  horizontal_lines
    
    def cluster_lines(self, vertical_lines, horizontal_lines, 
                      x_cluster_eps=20, y_cluster_eps=20):
        """对检测到的直线进行聚类"""
        
        # 聚类垂直直线（立柱）
        if vertical_lines:
            v_midpoints = np.array([[line['mid_x']] for line in vertical_lines])
            v_clustering = DBSCAN(eps=x_cluster_eps, min_samples=1).fit(v_midpoints)
            
            # 分组立柱
            v_groups = defaultdict(list)
            for idx, label in enumerate(v_clustering.labels_):
                v_groups[label].append(vertical_lines[idx])
        else:
            v_groups = {}
        
        # 聚类水平直线（横梁）
        if horizontal_lines:
            h_midpoints = np.array([[line['mid_y']] for line in horizontal_lines])
            # h_clustering = DBSCAN(eps=y_cluster_eps, min_samples=1).fit(h_midpoints)
            h_clustering = KMeans(n_clusters=3, random_state=42)
            h_clustering.fit(h_midpoints)
            
            
            # 分组横梁
            h_groups = defaultdict(list)
            for idx, label in enumerate(h_clustering.labels_):
                h_groups[label].append(horizontal_lines[idx])
        else:
            h_groups = {}
       
        # 合并同一组的直线
        merged_vertical = self._merge_vertical_groups(v_groups)
        merged_horizontal = self._merge_horizontal_groups(h_groups)
        
        return merged_vertical, merged_horizontal
    
    def _merge_vertical_groups(self, v_groups):
        """合并同一组的垂直直线"""
        merged = []
        for group_id, lines in v_groups.items():
            if not lines:
                continue
                
            # 计算平均位置
            avg_mid_x = np.mean([line['mid_x'] for line in lines])
            min_bottomy = min([line['bottomy'] for line in lines])
            max_topy = max([line['topy'] for line in lines])
            
            avg_length = np.mean([line['length'] for line in lines])
           
            merged.append({
                'group_id': group_id,
                'mid_x': int(avg_mid_x),
                'bottomy': int(min_bottomy),
                'topy': int(max_topy),
                'length': int(avg_length),
                'line_count': len(lines)
            })
        
        # 按x坐标排序
        merged.sort(key=lambda x: x['mid_x'])
        return merged
    
    def _merge_horizontal_groups(self, h_groups):
        """合并同一组的水平直线"""
        merged = []
        for group_id, lines in h_groups.items():
            if not lines:
                continue
                
            # 计算平均位置
            avg_mid_y = np.mean([line['mid_y'] for line in lines])
            min_left_x = min([line['left_x'] for line in lines])
            max_right_x = max([line['right_x'] for line in lines])
            min_bottomy = min([line['bottomy'] for line in lines])
            max_topy = max([line['topy'] for line in lines])
            avg_length = np.mean([line['length'] for line in lines])
            
            merged.append({
                'group_id': group_id,
                'mid_y': int(avg_mid_y),
                'left_x': int(min_left_x),
                'right_x': int(max_right_x),
                'bottomy': int(min_bottomy),
                'topy': int(max_topy),
                'length': int(avg_length),
                'line_count': len(lines)
            })
        
        # 按y坐标排序（从上到下）
        merged.sort(key=lambda x: x['mid_y'], reverse=True)
        return merged
    
    def assign_levels(self, verticals, horizontals, level_gap_thresh=50):
        """分配层数并建立横梁-立柱关系"""
        
        # 为每个横梁分配层数（从上到下，从1开始）
        for i, beam in enumerate(horizontals):
            beam['level'] = i + 1
        
        # 建立立柱与横梁的关系
        shelf_structure = []
        
        for v in verticals:
            v_x = v['mid_x']
            v_top = v['bottomy']
            v_bottom = v['topy']
            
            # 找出与此立柱相交的横梁
            supporting_beams = []
            for beam in horizontals:
                beam_y = beam['mid_y']
                beam_left = beam['left_x']
                beam_right = beam['right_x']
                
                # 检查横梁是否与立柱在y方向重叠，且x方向在横梁跨度内
                if (v_top <= beam_y <= v_bottom and 
                    beam_left <= v_x <= beam_right):
                    
                    supporting_beams.append({
                        'level': beam['level'],
                        'beam_y': beam_y,
                        'beam_id': beam['group_id']
                    })
            
            # 按层数排序
            supporting_beams.sort(key=lambda x: x['level'])
            
            shelf_structure.append({
                'column_id': v['group_id'],
                'x_position': v_x,
                'top': v_top,
                'bottom': v_bottom,
                'supported_levels': [b['level'] for b in supporting_beams],
                'beams': supporting_beams
            })
        
        return shelf_structure, horizontals
    
    def visualize_results(self, verticals, horizontals, shelf_structure, edges,
                         show_original=True, save_path=None):
        """可视化结果"""
        
        if show_original:
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            display_img = self.img.copy()
        else:
            fig, ax = plt.subplots(figsize=(12, 8))
            axes = [ax]
            display_img = np.zeros_like(self.img)
        
        # 绘制原始图像或空白背景
        axes[0].imshow(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Detected Shelf Structure')
        axes[0].axis('off')
        
        # 绘制立柱
        colors = plt.cm.Set1(np.linspace(0, 1, len(verticals)))
        for idx, v in enumerate(verticals):
            color = colors[idx % len(colors)]
            
            # 绘制立柱垂直线
            axes[0].plot([v['mid_x'], v['mid_x']], 
                        [v['bottomy'], v['topy']], 
                        color=color, linewidth=3, label=f'Column {idx+1}')
            
            # 标注立柱ID
            axes[0].text(v['mid_x'] + 10, v['bottomy'] - 10, 
                        f'C{idx+1}', color=color, fontsize=10, 
                        fontweight='bold', backgroundcolor='white')
        
        # 绘制横梁并标注层数
        beam_colors = plt.cm.tab20c(np.linspace(0, 1, len(horizontals)))
        for beam_idx, beam in enumerate(horizontals):
            color = beam_colors[beam_idx % len(beam_colors)]
            
            # 绘制横梁水平线
            axes[0].plot([beam['left_x'], beam['right_x']],
                        [beam['bottomy'], beam['mid_y']],
                        color=color, linewidth=2, linestyle='--')
            
            # 标注层数
            level_text = f'Level {beam["level"]}'
            text_x = beam['left_x'] + 20
            text_y = beam['mid_y'] - 10
            
            axes[0].text(text_x, text_y, level_text,
                        color='white', fontsize=12, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', 
                                 facecolor=color, alpha=0.8))
            
            # 在横梁上标记层高位置
            axes[0].scatter([beam['left_x'] + 50, beam['right_x'] - 50],
                           [beam['mid_y'], beam['mid_y']],
                           color=color, s=50, marker='s')
        
        # 绘制连接关系（立柱支撑的横梁）
        for structure in shelf_structure:
            v_x = structure['x_position']
            v_top = structure['top']
            v_bottom = structure['bottom']
            
            for beam in structure['beams']:
                beam_y = beam['beam_y']
                
                # 绘制从立柱到横梁的连接点
                axes[0].scatter(v_x, beam_y, color='red', 
                               s=100, zorder=5, marker='o')
        
        # 添加图例
        axes[0].legend(loc='upper right')
        
        # 如果有第二个子图，显示边缘检测结果
        if show_original:
            # 重新计算边缘用于显示
            # gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            # edges = cv2.Canny(gray, 50, 150)
            axes[1].imshow(edges, cmap='gray')
            axes[1].set_title('Edge Detection Result')
            axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")
        
        plt.show()
    
    # def print_shelf_report(self, shelf_structure, horizontals):
    #     """打印货架结构报告"""
    #     print("=" * 60)
    #     print("货架结构分析报告")
    #     print("=" * 60)
        
    #     print(f"\n检测到 {len(shelf_structure)} 根立柱:")
    #     for i, col in enumerate(shelf_structure):
    #         levels = ', '.join([f'L{level}' for level in col['supported_levels']])
    #         print(f"  立柱 {i+1}: 位置 x={col['x_position']}, "
    #               f"支撑层数: {levels}")
        
    #     print(f"\n检测到 {len(horizontals)} 层横梁:")
    #     for beam in horizontals:
    #         print(f"  第{beam['level']}层: 高度 y={beam['mid_y']}, "
    #               f"跨度 {beam['right_x'] - beam['left_x']} 像素")
        
    #     print(f"\n货架总层数: {len(horizontals)} 层")
    #     print("=" * 60)
    
    def detect_and_analyze(self, image_path, visualize=True):
        """完整的检测分析流程"""
        print(f"处理图像: {image_path}")
        
        # 1. 检测直线
        vertical_lines, horizontal_lines,edges = self.detect_lines(image_path)
        print(f"初步检测: {len(vertical_lines)} 条垂直线, {len(horizontal_lines)} 条水平线")
        
        # 2. 聚类直线
        merged_vertical, merged_horizontal = self.cluster_lines(
            vertical_lines, horizontal_lines,
            x_cluster_eps=20, y_cluster_eps=15
        )
        print(f"聚类后: {len(merged_vertical)} 根立柱, {len(merged_horizontal)} 层横梁")
        
        # 3. 分配层数
        shelf_structure, leveled_horizontal = self.assign_levels(
            merged_vertical, merged_horizontal
        )
        
 
        
        # 5. 可视化
        if visualize:
            self.visualize_results(
                merged_vertical, leveled_horizontal, shelf_structure,
                show_original=True,
                save_path='shelf_detection_result.png',
                edges=edges
            )
        
        return shelf_structure, leveled_horizontal
        return 0,0


# 使用示例
if __name__ == "__main__":
    # 创建检测器
    detector = ShelfDetector(
        vertical_angle_thresh=20,    # 垂直角度阈值
        horizontal_angle_thresh=20,  # 水平角度阈值
        min_vertical_length=60,      # 最小立柱长度
        min_horizontal_length=60     # 最小横梁长度
    )
    
    # 检测货架结构
    image_path = "ranking.jpg"  # 替换为您的图像路径
    
    structure, levels = detector.detect_and_analyze(image_path)
    
