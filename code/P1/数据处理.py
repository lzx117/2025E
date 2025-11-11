import pandas as pd

def smooth_column(col):
    """对一列数据进行简单平滑处理：用前后各一个邻居的平均数替代原始值"""
    smoothed = col.copy()
    for i in range(1, len(col) - 1):
        smoothed.iloc[i] = (col.iloc[i - 1] + col.iloc[i] + col.iloc[i + 1]) / 3
    return smoothed

def process_excel(file_path, output_path):
    # 读取Excel
    df = pd.read_excel(file_path)
    
    # 清理数据：去除含有0或None的行（假设所有数值列都要检查）
    df = df.dropna()
    df = df[(df != 0).all(axis=1)]
    
    # 对每一列（除帧号）做平滑处理
    columns = df.columns.tolist()
    frame_col = columns[0]  # 假设第一列是帧号
    for col in columns[1:]:
        df[col] = smooth_column(df[col])
    
    # 调整帧号列为0到结尾的顺序
    df[frame_col] = range(len(df))
    
    # 保存结果
    df.to_excel(output_path, index=False)
    print(f"处理完成，已保存到 {output_path}")

# 用法示例
if __name__ == "__main__":
    # for i in range(9,10):
    #     for y in range(1,2):
    #         input_path = f"附件\附件3\姿势调整前\运动者{i}第{y}次的跳远位置信息.xlsx"
    #         output_path = f"excel_data\附件3\姿势调整前\运动者{i}第{y}次的跳远位置信息.xlsx"
    #         process_excel(input_path, output_path)
    input_path = f"附件\附件5\运动者11的跳远位置信息.xlsx"
    output_path = f"excel_data\附件5\运动者11的跳远位置信息.xlsx"
    process_excel(input_path, output_path)