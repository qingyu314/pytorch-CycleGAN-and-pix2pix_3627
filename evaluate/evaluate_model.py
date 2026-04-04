import argparse
import os
import time
from metrics import MetricFactory 

def main():
    parser = argparse.ArgumentParser(description="超声图像质量全自动评测脚本 (纯算分版)")
    
    # 核心路径传参 (-H 和 -R)
    parser.add_argument('-H', '--hq_dir', type=str, required=True, 
                        help='高质量参考图像(HQ)目录')
    parser.add_argument('-R', '--restored_dir', type=str, required=True, 
                        help='去伪影后(Restored)或含伪影的图像目录')
    
    # 匹配后缀 (你提到的文件匹配逻辑)
    parser.add_argument('-s', '--match_suffix', type=str, default="", 
                        help='待评测图像相对于HQ图像多出的后缀(如 _speckle)。完全一致则不传此参数')
    
    # 指标选择
    parser.add_argument('--metrics', nargs='+', default=['psnr', 'ssim', 'fid'], 
                        help='需要计算的指标列表。默认: psnr ssim fid')
    
    # 硬件支持
    parser.add_argument('-d', '--device', type=str, default='cuda', 
                        help='运算设备 (仅用于加速 FID 提特征，默认: cuda)')
    
    args = parser.parse_args()

    # 路径合法性检查
    if not os.path.exists(args.hq_dir):
        raise FileNotFoundError(f"[错误] 找不到高质量图像目录: {args.hq_dir}")
    if not os.path.exists(args.restored_dir):
        raise FileNotFoundError(f"[错误] 找不到待评测图像目录: {args.restored_dir}")

    print("\n" + "="*50)
    print(f"[*] 开始评测流程")
    print(f"    参考图目录 (HQ) : {args.hq_dir}")
    print(f"    待评测目录 (Test): {args.restored_dir}")
    if args.match_suffix:
        print(f"    后缀匹配规则    : 抹除 '{args.match_suffix}' 以寻找原图")
    print("="*50)
    
    results = {}
    start_time = time.time()
    
    # 循环计算每个指标
    for metric_name in args.metrics:
        try:
            evaluator = MetricFactory.get_metric(metric_name, device=args.device)
            score = evaluator.evaluate(hq_dir=args.hq_dir, 
                                       fake_dir=args.restored_dir, 
                                       match_suffix=args.match_suffix)
            results[metric_name.upper()] = score
            print(f"-> {metric_name.upper()}: {score:.4f}")
        except Exception as e:
            print(f"[错误] 计算 {metric_name.upper()} 失败: {str(e)}")

    # 打印格式化的结果表格，方便你直接复制进论文
    elapsed_time = time.time() - start_time
    print("\n" + "="*50)
    print(f"[*] 评测完成！耗时: {elapsed_time:.2f} 秒")
    print("-" * 50)
    for k, v in results.items(): 
        print(f"    {k}: {v:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()