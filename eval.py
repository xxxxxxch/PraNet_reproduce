import os
import numpy as np
import cv2
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import convolve
import warnings
warnings.filterwarnings('ignore')

# 定义所有评估指标函数
class Metrics:
    @staticmethod
    def cal_mae(smap, gt_img):
        """计算平均绝对误差MAE"""
        if smap.shape != gt_img.shape:
            raise ValueError("Saliency map and gt Image have different sizes!")
        
        # 二值化GT（大于128为前景）
        gt_img = gt_img > 128  # 直接转为布尔型，统一处理
        
        smap = smap.astype(np.float64) / 255.0 if (smap.size > 0 and smap.max() > 1) else smap.astype(np.float64)
        
        fg_pixels = smap[gt_img]
        fg_err_sum = np.sum(1 - fg_pixels) if fg_pixels.size > 0 else 0
        bg_err_sum = np.sum(smap[~gt_img]) if smap[~gt_img].size > 0 else 0
        mae = (fg_err_sum + bg_err_sum) / gt_img.size if gt_img.size > 0 else 0
        return mae

    @staticmethod
    def alignment_term(dfm, dgt):
        """计算对齐项（Emeasure辅助函数）"""
        mu_fm = np.mean(dfm) if dfm.size > 0 else 0
        mu_gt = np.mean(dgt) if dgt.size > 0 else 0
        
        align_fm = dfm - mu_fm
        align_gt = dgt - mu_gt
        
        align_matrix = 2 * (align_gt * align_fm) / (align_gt**2 + align_fm**2 + np.finfo(np.float64).eps)
        return align_matrix

    @staticmethod
    def enhanced_alignment_term(align_matrix):
        """增强对齐项（Emeasure辅助函数）"""
        return ((align_matrix + 1) ** 2) / 4

    @staticmethod
    def emeasure(fm, gt):
        """计算增强对齐度量Emeasure"""
        # 统一转为布尔型
        fm_bool = fm.astype(bool)
        gt_bool = gt.astype(bool)
        
        # 转为浮点型用于计算
        dfm = fm_bool.astype(np.float64)
        dgt = gt_bool.astype(np.float64)
        
        # 修复：使用布尔型判断前景/背景是否为空
        if not np.any(gt_bool):  # 无前景（全背景）
            enhanced_matrix = 1.0 - dfm
        elif np.all(gt_bool):   # 无背景（全前景）
            enhanced_matrix = dfm
        else:
            align_matrix = Metrics.alignment_term(dfm, dgt)
            enhanced_matrix = Metrics.enhanced_alignment_term(align_matrix)
        
        score = np.sum(enhanced_matrix) / (gt.size - 1 + np.finfo(np.float64).eps) if gt.size > 0 else 0
        return score

    @staticmethod
    def fmeasure_calu(smap, gt_map, threshold=None):
        """计算Fmeasure、Recall、Precision、Dice、IoU、Specificity"""
        # 归一化到0-1
        smap = smap.astype(np.float64) / 255.0 if (smap.size > 0 and smap.max() > 1) else smap.astype(np.float64)
        gt_map = gt_map.astype(bool)
        
        if threshold is None:
            threshold = 2 * np.mean(smap) if smap.size > 0 else 0.5
        threshold = min(threshold, 1.0)
        
        # 二值化预测图
        label3 = (smap >= threshold).astype(np.uint8)
        
        num_rec = np.sum(label3 == 1)  # FP+TP
        num_no_rec = np.sum(label3 == 0)  # FN+TN
        label_and = (label3 & gt_map).astype(np.uint8)
        num_and = np.sum(label_and == 1)  # TP
        num_obj = np.sum(gt_map)  # TP+FN
        num_pred = num_rec  # FP+TP
        
        fn = num_obj - num_and
        fp = num_rec - num_and
        tn = num_no_rec - fn
        
        if num_and == 0:
            pre = 0
            recall = 0
            fmeasure = 0
            dice = 0
            specif = 0
            iou = 0
        else:
            iou = num_and / (fn + num_rec + np.finfo(np.float64).eps)
            pre = num_and / (num_rec + np.finfo(np.float64).eps)
            recall = num_and / (num_obj + np.finfo(np.float64).eps)
            specif = tn / (tn + fp + np.finfo(np.float64).eps) if (tn + fp) > 0 else 0
            dice = 2 * num_and / (num_obj + num_pred + np.finfo(np.float64).eps)
            fmeasure = 2 * pre * recall / (pre + recall + np.finfo(np.float64).eps)  # beta=1
        
        return pre, recall, specif, dice, fmeasure, iou

    @staticmethod
    def original_wfb(fg, gt):
        """计算加权F-beta度量WFb"""
        if fg.size == 0:
            return 0.0
            
        if fg.dtype != np.float64:
            fg = fg.astype(np.float64)
        if fg.max() > 1 or fg.min() < 0:
            fg = fg / 255.0 if fg.max() > 1 else fg
        
        gt_bool = gt.astype(bool)
        dgt = gt_bool.astype(np.float64)
        e = np.abs(fg - dgt)
        
        # 距离变换
        dst, idxt = distance_transform_edt(~gt_bool, return_indices=True)
        
        # 高斯核
        k = cv2.getGaussianKernel(7, 5)
        k = np.outer(k, k.transpose())
        
        et = e.copy()
        et[~gt_bool] = et[tuple(idxt[:, ~gt_bool])] if np.any(~gt_bool) else et
        
        ea = convolve(et, k, mode='constant', cval=0)
        min_e_ea = e.copy()
        min_e_ea[gt_bool & (ea < e)] = ea[gt_bool & (ea < e)] if np.any(gt_bool & (ea < e)) else min_e_ea
        
        # 像素重要性
        b = np.ones_like(gt_bool, dtype=np.float64)
        b[~gt_bool] = 2.0 - np.exp(np.log(0.5) / 5 * dst[~gt_bool]) if np.any(~gt_bool) else b
        
        ew = min_e_ea * b
        
        tpw = np.sum(dgt) - np.sum(ew[gt_bool]) if np.any(gt_bool) else 0
        fpw = np.sum(ew[~gt_bool]) if np.any(~gt_bool) else 0
        
        r = 1 - np.mean(ew[gt_bool]) if (np.sum(gt_bool) > 0 and ew[gt_bool].size > 0) else 0
        p = tpw / (tpw + fpw + np.finfo(np.float64).eps)
        
        q = 2 * r * p / (r + p + np.finfo(np.float64).eps)
        return q

    @staticmethod
    def object_score(prediction, gt):
        """计算目标相似度（StructureMeasure辅助函数）"""
        if prediction.size == 0:
            return 0.0
        
        prediction = prediction.astype(np.float64)
        if prediction.max() > 1:
            prediction = prediction / 255.0
        
        mask = gt.astype(bool)
        if np.sum(mask) == 0:
            return 0.0
        
        pred_masked = prediction[mask]
        if pred_masked.size == 0:
            return 0.0
            
        x = np.mean(pred_masked)
        sigma_x = np.std(pred_masked)
        
        score = 2.0 * x / (x**2 + 1.0 + sigma_x + np.finfo(np.float64).eps)
        return score

    @staticmethod
    def s_object(prediction, gt):
        """计算目标级结构相似度"""
        gt_bool = gt.astype(bool)
        # 前景相似度
        pred_fg = prediction.copy()
        pred_fg[~gt_bool] = 0
        o_fg = Metrics.object_score(pred_fg, gt_bool)
        
        # 背景相似度
        pred_bg = 1.0 - prediction
        pred_bg[gt_bool] = 0
        o_bg = Metrics.object_score(pred_bg, ~gt_bool)
        
        u = np.mean(gt_bool) if gt_bool.size > 0 else 0
        q = u * o_fg + (1 - u) * o_bg
        return q

    @staticmethod
    def centroid(gt):
        """计算GT的质心（鲁棒版）"""
        gt_bool = gt.astype(bool)
        rows, cols = gt_bool.shape
        
        # 处理全黑GT
        if np.sum(gt_bool) == 0:
            x = max(1, cols // 2)  # 避免x=0导致分割出空区域
            y = max(1, rows // 2)  # 避免y=0导致分割出空区域
        else:
            total = np.sum(gt_bool)
            i = np.arange(cols)
            j = np.arange(rows)[:, np.newaxis]
            x = np.round(np.sum(np.sum(gt_bool, axis=0) * i) / total).astype(int)
            y = np.round(np.sum(np.sum(gt_bool, axis=1) * j) / total).astype(int)
        
        # 确保质心不在边界（避免分割出空区域）
        x = np.clip(x, 1, cols-2)
        y = np.clip(y, 1, rows-2)
        
        return x, y

    @staticmethod
    def divide_gt(gt, x, y):
        """将GT分为四个区域并计算权重（鲁棒版）"""
        gt_bool = gt.astype(bool)
        hei, wid = gt_bool.shape
        area = wid * hei if (wid * hei) > 0 else 1
        
        # 分割区域（确保每个区域至少有1个像素）
        lt = gt_bool[:y, :x] if (y > 0 and x > 0) else np.array([[]], dtype=bool)
        rt = gt_bool[:y, x:] if (y > 0 and (wid - x) > 0) else np.array([[]], dtype=bool)
        lb = gt_bool[y:, :x] if ((hei - y) > 0 and x > 0) else np.array([[]], dtype=bool)
        rb = gt_bool[y:, x:] if ((hei - y) > 0 and (wid - x) > 0) else np.array([[]], dtype=bool)
        
        # 计算权重（避免除以零）
        w1 = (x * y) / area if area > 0 else 0.25
        w2 = ((wid - x) * y) / area if area > 0 else 0.25
        w3 = (x * (hei - y)) / area if area > 0 else 0.25
        w4 = max(0, 1.0 - w1 - w2 - w3)
        
        return lt, rt, lb, rb, w1, w2, w3, w4

    @staticmethod
    def divide_prediction(prediction, x, y):
        """将预测图分为四个区域（鲁棒版）"""
        if prediction.size == 0:
            return np.array([[]]), np.array([[]]), np.array([[]]), np.array([[]])
            
        hei, wid = prediction.shape
        
        # 分割区域（确保每个区域至少有1个像素）
        lt = prediction[:y, :x] if (y > 0 and x > 0) else np.array([[]], dtype=np.float64)
        rt = prediction[:y, x:] if (y > 0 and (wid - x) > 0) else np.array([[]], dtype=np.float64)
        lb = prediction[y:, :x] if ((hei - y) > 0 and x > 0) else np.array([[]], dtype=np.float64)
        rb = prediction[y:, x:] if ((hei - y) > 0 and (wid - x) > 0) else np.array([[]], dtype=np.float64)
        
        return lt, rt, lb, rb

    @staticmethod
    def ssim(prediction, gt):
        """计算区域SSIM（StructureMeasure辅助函数，鲁棒版）"""
        # 处理空数组
        if prediction.size == 0 or gt.size == 0:
            return 0.0
            
        gt_bool = gt.astype(bool)
        dgt = gt_bool.astype(np.float64)
        prediction = prediction.astype(np.float64)
        
        # 归一化（先检查数组非空）
        if prediction.max() > 1:
            prediction = prediction / 255.0
        
        hei, wid = prediction.shape
        n = wid * hei if (wid * hei) > 1 else 2  # 避免n-1=0
        
        x = np.mean(prediction)
        y = np.mean(dgt)
        
        sigma_x2 = np.sum((prediction - x) ** 2) / (n - 1 + np.finfo(np.float64).eps)
        sigma_y2 = np.sum((dgt - y) ** 2) / (n - 1 + np.finfo(np.float64).eps)
        sigma_xy = np.sum((prediction - x) * (dgt - y)) / (n - 1 + np.finfo(np.float64).eps)
        
        alpha = 4 * x * y * sigma_xy
        beta = (x**2 + y**2) * (sigma_x2 + sigma_y2)
        
        if alpha != 0:
            q = alpha / (beta + np.finfo(np.float64).eps)
        elif alpha == 0 and beta == 0:
            q = 1.0
        else:
            q = 0.0
        return q

    @staticmethod
    def s_region(prediction, gt):
        """计算区域级结构相似度（鲁棒版）"""
        if prediction.size == 0 or gt.size == 0:
            return 0.0
            
        gt_bool = gt.astype(bool)
        x, y = Metrics.centroid(gt_bool)
        gt1, gt2, gt3, gt4, w1, w2, w3, w4 = Metrics.divide_gt(gt_bool, x, y)
        pred1, pred2, pred3, pred4 = Metrics.divide_prediction(prediction, x, y)
        
        # 计算每个区域的SSIM（处理空区域）
        q1 = Metrics.ssim(pred1, gt1) if (pred1.size > 0 and gt1.size > 0) else 0.0
        q2 = Metrics.ssim(pred2, gt2) if (pred2.size > 0 and gt2.size > 0) else 0.0
        q3 = Metrics.ssim(pred3, gt3) if (pred3.size > 0 and gt3.size > 0) else 0.0
        q4 = Metrics.ssim(pred4, gt4) if (pred4.size > 0 and gt4.size > 0) else 0.0
        
        q = w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4
        return q

    @staticmethod
    def structure_measure(prediction, gt):
        """计算结构度量StructureMeasure（鲁棒版）"""
        if prediction.size == 0 or gt.size == 0:
            return 0.0
            
        prediction = prediction.astype(np.float64)
        if prediction.max() > 1:
            prediction = prediction / 255.0
        
        gt_bool = gt.astype(bool)
        y = np.mean(gt_bool) if gt_bool.size > 0 else 0
        
        if y == 0:
            x = np.mean(prediction) if prediction.size > 0 else 0
            q = 1.0 - x
        elif y == 1:
            x = np.mean(prediction) if prediction.size > 0 else 0
            q = x
        else:
            alpha = 0.5
            q_obj = Metrics.s_object(prediction, gt_bool)
            q_region = Metrics.s_region(prediction, gt_bool)
            q = alpha * q_obj + (1 - alpha) * q_region
            q = max(q, 0)
        return q

# 主评估函数
def evaluate_dataset(gt_root, pred_root, datasets):
    """
    评估指定数据集
    :param gt_root: 原始GT数据根目录
    :param pred_root: 预测结果根目录
    :param datasets: 数据集名称列表
    """
    metrics = Metrics()
    # 定义基础指标列表（避免遍历过程中添加新键）
    base_metrics = ['MAE', 'Emeasure', 'Fmeasure', 'Dice', 'IoU', 'WFb', 'StructureMeasure']
    # 初始化结果字典：分离原始数据和平均指标
    results = {
        ds: {
            'raw': {m: [] for m in base_metrics},
            'avg': {m: 0.0 for m in base_metrics}
        } 
        for ds in datasets
    }
    
    for dataset in datasets:
        print(f"\n===== 评估数据集: {dataset} =====")
        gt_dir = os.path.join(gt_root, dataset, 'masks')  # 假设GT在masks子文件夹
        pred_dir = os.path.join(pred_root, dataset)
        
        # 检查目录是否存在
        if not os.path.exists(gt_dir):
            raise FileNotFoundError(f"GT目录不存在: {gt_dir}")
        if not os.path.exists(pred_dir):
            raise FileNotFoundError(f"预测目录不存在: {pred_dir}")
        
        # 获取所有GT文件（按名称排序）
        gt_files = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        pred_files = sorted([f for f in os.listdir(pred_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        if len(gt_files) != len(pred_files):
            raise ValueError(f"{dataset}数据集GT和预测文件数量不匹配！GT:{len(gt_files)}, 预测:{len(pred_files)}")
        
        # 遍历每个文件对
        valid_count = 0
        for idx, (gt_file, pred_file) in enumerate(zip(gt_files, pred_files)):
            # 读取GT和预测图
            gt_path = os.path.join(gt_dir, gt_file)
            pred_path = os.path.join(pred_dir, pred_file)
            
            gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            pred_img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            
            if gt_img is None or pred_img is None:
                print(f"警告：跳过文件 {gt_file}/{pred_file}（读取失败）")
                continue
            
            # 调整预测图尺寸匹配GT
            if pred_img.shape != gt_img.shape:
                pred_img = cv2.resize(pred_img, (gt_img.shape[1], gt_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            
            # 计算所有指标（增加空数组保护）
            if gt_img.size == 0 or pred_img.size == 0:
                print(f"警告：跳过文件 {gt_file}/{pred_file}（空图像）")
                continue
            
            mae = metrics.cal_mae(pred_img, gt_img)
            emeasure = metrics.emeasure(pred_img, gt_img)
            pre, recall, specif, dice, fmeasure, iou = metrics.fmeasure_calu(pred_img, gt_img)
            wfb = metrics.original_wfb(pred_img, gt_img)
            sm = metrics.structure_measure(pred_img, gt_img)
            
            # 保存原始结果
            results[dataset]['raw']['MAE'].append(mae)
            results[dataset]['raw']['Emeasure'].append(emeasure)
            results[dataset]['raw']['Fmeasure'].append(fmeasure)
            results[dataset]['raw']['Dice'].append(dice)
            results[dataset]['raw']['IoU'].append(iou)
            results[dataset]['raw']['WFb'].append(wfb)
            results[dataset]['raw']['StructureMeasure'].append(sm)
            
            valid_count += 1
            if (idx + 1) % 50 == 0:
                print(f"已处理 {idx + 1}/{len(gt_files)} 文件（有效：{valid_count}）")
        
        # 计算并保存平均指标（遍历静态列表，不修改原字典结构）
        print(f"\n{dataset} 平均指标（有效样本数：{len(results[dataset]['raw']['MAE'])}）：")
        for metric in base_metrics:
            raw_values = results[dataset]['raw'][metric]
            if len(raw_values) == 0:
                avg_val = 0.0
            else:
                avg_val = np.mean(raw_values)
            results[dataset]['avg'][metric] = avg_val
            # 打印时保留三位小数
            print(f"  {metric}: {avg_val:.3f}")
    
    # 打印所有数据集汇总结果
    print("\n===== 所有数据集汇总结果 =====")
    for dataset in datasets:
        print(f"\n{dataset}:")
        for metric in base_metrics:
            # 汇总打印保留三位小数
            print(f"  {metric}: {results[dataset]['avg'][metric]:.3f}")
    
    # 转换为兼容原有逻辑的结果格式（便于后续保存CSV）
    compat_results = {}
    for ds in datasets:
        compat_results[ds] = {}
        # 原始数据
        for m in base_metrics:
            compat_results[ds][m] = results[ds]['raw'][m]
        # 平均数据
        for m in base_metrics:
            compat_results[ds][f'avg_{m}'] = results[ds]['avg'][m]
    
    return compat_results

# 主函数
if __name__ == "__main__":
    # 配置路径
    GT_ROOT = r"./data/TestDataset"
    PRED_ROOT = r"./results/PraNet"
    DATASETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
    
    # 执行评估
    final_results = evaluate_dataset(GT_ROOT, PRED_ROOT, DATASETS)

    summary_data = []
    for ds in DATASETS:
        row = {'Dataset': ds}
        for metric in ['MAE', 'Emeasure', 'Fmeasure', 'Dice', 'IoU', 'WFb', 'StructureMeasure']:
            # 保留三位小数后存入CSV
            row[metric] = round(final_results[ds][f'avg_{metric}'], 3)
        summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    # CSV保存时保留三位小数（避免科学计数法）
    df.to_csv('evaluation_results.csv', index=False, encoding='utf-8', float_format='%.3f')
    print("\n结果已保存到 evaluation_results.csv")