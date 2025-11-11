from __future__ import annotations
from pathlib import Path
import re
from typing import List, Dict
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter

SCALE_M_PER_PX: float = 0.003515  # 1 pixel = 0.003515 meters
ROUND_DECIMALS: int = 4
XY_COL_PATTERN = re.compile(r"^\s*\d+_[XY]\s*$")

def pick_xy_columns(df: pd.DataFrame) -> List[str]:
    cols = []
    for c in df.columns:
        cs = str(c).strip()
        if XY_COL_PATTERN.match(cs) or cs.endswith("_X") or cs.endswith("_Y"):
            cols.append(c)
    return cols

def convert_sheet(df: pd.DataFrame, scale: float = SCALE_M_PER_PX) -> pd.DataFrame:
    df = df.copy()
    xy_cols = pick_xy_columns(df)
    if xy_cols:
        df[xy_cols] = (df[xy_cols] * scale).round(ROUND_DECIMALS)
    return df

def detect_suspension_frame_range(df: pd.DataFrame, frame_column: str = "帧号") -> Dict[str, int]:
    """
    Detects the suspension frame range (滞空阶段) based on the X direction.
    This function assumes the df contains the relevant columns and calculates the suspension phase
    using the X-axis position of the center of gravity.
    """
    # Extract columns for X and Y positions
    x_cols = [col for col in df.columns if col.endswith('_X')]
    if not x_cols:
        raise ValueError("No X-position columns found")
    
    # Calculate the center of gravity (simplified version)
    cog_x = df[x_cols].mean(axis=1)  # Mean X across all points for simplicity
    
    # Smooth the X position to reduce noise
    cog_x_smooth = savgol_filter(cog_x, window_length=5, polyorder=2)
    
    # Calculate the first and second derivatives (velocity and acceleration)
    x_diff1 = np.gradient(cog_x_smooth)  # Velocity
    x_diff2 = np.gradient(x_diff1)      # Acceleration
    
    # Identify the start and end of the suspension phase based on velocity and acceleration
    takeoff_frame = np.argmax(x_diff1 > 0)  # Find where the velocity starts increasing (takeoff)
    landing_frame = np.argmax(x_diff1 < 0)  # Find where the velocity starts decreasing (landing)
    
    return {"takeoff_frame": takeoff_frame, "landing_frame": landing_frame}

def convert_excel_file(in_path: Path, out_path: Path, scale: float = SCALE_M_PER_PX) -> Dict[str, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    xls = pd.ExcelFile(in_path)
    summary = {"sheets": 0, "converted_cols_total": 0}
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            xy_cols = pick_xy_columns(df)
            df_conv = convert_sheet(df, scale=scale)
            
            # Extract suspension phase frames and retain only relevant data
            suspension_range = detect_suspension_frame_range(df)
            df_conv = df_conv.iloc[suspension_range['takeoff_frame']: suspension_range['landing_frame'] + 1]
            
            # Save the modified dataframe
            df_conv.to_excel(writer, sheet_name=sheet_name, index=False)
            summary["sheets"] += 1
            summary["converted_cols_total"] += len(xy_cols)
    
    return summary

def process_directory(input_dir: Path, output_dir: Path, only_name_contains: str = "位置信息") -> Dict[str, int]:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()

    count_files = 0
    count_sheets = 0
    count_cols = 0

    for in_file in input_dir.rglob("*.xlsx"):
        if only_name_contains and (only_name_contains not in in_file.name):
            continue
        rel = in_file.relative_to(input_dir)
        out_file = output_dir / rel
        summary = convert_excel_file(in_file, out_file)
        count_files += 1
        count_sheets += summary["sheets"]
        count_cols += summary["converted_cols_total"]

    return {"files": count_files, "sheets": count_sheets, "converted_cols_total": count_cols}

def main():
    input_file = r"excel_data\附件3"
    output_file = r"P2_result"

    input_dir = Path(input_file)
    output_dir = Path(output_file)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    stats = process_directory(input_dir, output_dir)
    print(f"Done. Converted {stats['files']} files, {stats['sheets']} sheets total; "
          f"{stats['converted_cols_total']} XY columns converted.")
    print(f"Output written under: {output_dir}")

if __name__ == "__main__":
    main()
