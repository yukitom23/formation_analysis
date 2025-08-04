import numpy as np
import pandas as pd

def correct_position_list(position_list, threshold=100):
    # ステップ1: リストを DataFrame に変換
    df = pd.DataFrame(position_list, columns=['x', 'y'])

    # ステップ2: 外れ値検出
    outlier_mask = pd.Series(False, index=df.index)
    for i in range(1, len(df)):
        if df.iloc[i].isnull().any() or df.iloc[i - 1].isnull().any():
            continue
        dist = np.linalg.norm(df.iloc[i] - df.iloc[i - 1])
        if dist > threshold:
            outlier_mask[i] = True

    # ステップ3: 外れ値と欠損を NaN に
    df[outlier_mask] = np.nan

    # ステップ4: 線形補完（連続欠損にも対応）
    df.interpolate(method='linear', inplace=True)

    # ステップ5: 両端補完（前後）
    df.fillna(method='bfill', inplace=True)
    df.fillna(method='ffill', inplace=True)

    # ステップ6: リスト形式に戻して返す
    return df.values.tolist()

# 🔧 使用例
positions = [
    [100, 200],
    [102, 202],
    [105, 205],
    [800, 950],   # 外れ値
    [900, 1000],  # 外れ値
    [107, 210],
    [110, 213],
    [113, 215]
]

corrected_positions = correct_position_list(positions, threshold=100)

print("修正後:")
for i, (x, y) in enumerate(corrected_positions):
    print(f"Frame {i}: x={x:.1f}, y={y:.1f}")