import os
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import numpy as np
import xarray as xr
import pyproj
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pykrige.uk import UniversalKriging
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'images'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TIME = datetime.now(timezone.utc)
STAMP = RUN_TIME.strftime('%Y_%m_%d_%H_%M_%S')

# -----------------------------
# 0. 自動下載 CWA 測站 JSON（存在即覆蓋）
# -----------------------------
json_url = "https://cwaopendata.s3.ap-northeast-1.amazonaws.com/Observation/O-A0001-001.json"
json_file = DATA_DIR / "O-A0001-001.json"

print("下載最新測站資料中...")

try:
    r = requests.get(json_url, timeout=30)
    r.raise_for_status()

    with open(json_file, "wb") as f:
        f.write(r.content)

    print("測站資料下載完成，已覆蓋原檔：", json_file)

except Exception as e:
    print("下載測站資料失敗，改使用本機既有檔案")
    print("錯誤原因：", e)

# -----------------------------
# 1. 讀取 CWA JSON 測站資料
# -----------------------------
with open(json_file, 'r', encoding='utf-8') as f:
    raw = json.load(f)

stations = raw["cwaopendata"]["dataset"]["Station"]

lats, lons, temps, elevs = [], [], [], []

for st in stations:
    try:
        # WGS84 座標
        coords = st["GeoInfo"]["Coordinates"]
        wgs84 = [c for c in coords if c["CoordinateName"]=="WGS84"][0]
        lat = float(wgs84["StationLatitude"])
        lon = float(wgs84["StationLongitude"])

        # 溫度
        t = float(st["WeatherElement"]["AirTemperature"])

        # 海拔
        z = float(st["GeoInfo"].get("StationAltitude", 0))

        # 履歷採用合理溫度範圍 -20 至 50 °C；-99 等缺值也會被排除。
        if -20 <= t <= 50:
            lats.append(lat)
            lons.append(lon)
            temps.append(t)
            elevs.append(z)
    except Exception as e:
        print("跳過測站:", st.get("StationName","?"), e)
        continue

lats = np.array(lats)
lons = np.array(lons)
temps = np.array(temps)
elevs = np.array(elevs)
print("有效測站數:", len(temps))

if len(temps) == 0:
    raise ValueError("沒有有效測站資料！")

# -----------------------------
# 2. 投影到 EPSG:3826 (TWD97 TM2)
# -----------------------------
proj_src = pyproj.CRS("EPSG:4326")
proj_dst = pyproj.CRS("EPSG:3826")
project = pyproj.Transformer.from_crs(proj_src, proj_dst, always_xy=True).transform
x_proj, y_proj = project(lons, lats)

# -----------------------------
# 3. 建立 1km 網格
# -----------------------------
from rasterio.transform import from_origin

grid_res = 1000

xmin = np.floor(x_proj.min() / grid_res) * grid_res
xmax = np.ceil(x_proj.max() / grid_res) * grid_res
ymin = np.floor(y_proj.min() / grid_res) * grid_res
ymax = np.ceil(y_proj.max() / grid_res) * grid_res

nx = int((xmax - xmin) / grid_res) + 1
ny = int((ymax - ymin) / grid_res) + 1

x = xmin + np.arange(nx) * grid_res
y = ymax - np.arange(ny) * grid_res   # 由北往南，避免翻轉

grid_x, grid_y = np.meshgrid(x, y)

grid_transform = from_origin(xmin, ymax, grid_res, grid_res)

print("網格大小:", ny, nx)

# -----------------------------
# 4. 載入 DEM 並重採樣到 1km（正確對齊版）
# -----------------------------
dem_file = DATA_DIR / "dem" / "DEM_taiwan_1km.tif"

with rasterio.open(dem_file) as src:
    print("DEM CRS:", src.crs)
    print("DEM bounds:", src.bounds)

    dem_resampled = np.empty((ny, nx), dtype=np.float32)

    reproject(
        source=rasterio.band(src, 1),
        destination=dem_resampled,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=grid_transform,
        dst_crs=proj_dst,
        resampling=Resampling.bilinear,
        dst_nodata=np.nan
    )

dem_resampled[dem_resampled < -100] = np.nan
print("DEM resampled min/max:", np.nanmin(dem_resampled), np.nanmax(dem_resampled))


# -----------------------------
# 補 DEM NaN (最近鄰；distance transform 避免 griddata 建立大型點集合)
# -----------------------------
from scipy.ndimage import distance_transform_edt

dem_filled = dem_resampled.copy()
valid_mask = np.isfinite(dem_resampled)
invalid_mask = ~valid_mask

if np.any(invalid_mask):
    nearest_indices = distance_transform_edt(
        invalid_mask, return_distances=False, return_indices=True
    )
    dem_filled[invalid_mask] = dem_resampled[
        nearest_indices[0][invalid_mask], nearest_indices[1][invalid_mask]
    ]


# -----------------------------
# 5. 依履歷以 Universal Kriging 直接納入緯度與海拔線性趨勢
# -----------------------------
# PDF 履歷規定趨勢函數為緯度、海拔高度的線性權重關係，係數由該時點
# 測站資料推求。以 specified drift 直接放入 UK 方程式，不另做殘差
# Kriging，也不在網格上事後加回趨勢。
# -----------------------------
# 6. Universal Kriging (latitude + elevation specified drift)
# -----------------------------
UK = UniversalKriging(
    x_proj, y_proj, temps,
    variogram_model='linear',
    drift_terms=['specified'],
    specified_drift=[lats, elevs],
    verbose=False,
    enable_plotting=False,
    pseudo_inv=True
)

# 建立每個輸出格點的緯度，作為 UK 的第一個指定趨勢因子。
proj_inv = pyproj.Transformer.from_crs(proj_dst, proj_src, always_xy=True).transform
_, grid_lat = proj_inv(grid_x, grid_y)

# 分塊執行控制記憶體；模型與半變異函數只建立一次。
T_grid = np.full((ny, nx), np.nan, dtype=np.float32)
block_size = 250
print("開始分塊 Universal Kriging...")

for i0 in range(0, ny, block_size):
    for j0 in range(0, nx, block_size):
        i1 = min(i0+block_size, ny)
        j1 = min(j0+block_size, nx)
        # 直接傳入對應座標向量與網格趨勢因子，避免重建 meshgrid/unique。
        bx = x[j0:j1]
        by = y[i0:i1]
        lat_block = grid_lat[i0:i1, j0:j1]
        elev_block = dem_filled[i0:i1, j0:j1]
        try:
            T_block, _ = UK.execute(
                'grid', bx, by,
                backend='vectorized',
                specified_drift_arrays=[lat_block, elev_block]
            )
            T_grid[i0:i1, j0:j1] = np.asarray(T_block, dtype=np.float32)
        except Exception as e:
            print(f"區塊 ({i0}:{i1}, {j0}:{j1}) 內插失敗:", e)

print("Universal Kriging 網格內插完成")



# -----------------------------
# 8. 輸出 NetCDF
# -----------------------------
# -----------------------------
# 8. 輸出 NetCDF（座標嚴格同步版）
# -----------------------------
ds = xr.Dataset(
    data_vars={
        "T2M": (["y","x"], T_grid)
    },
    coords={
        "x": (["x"], x),
        "y": (["y"], y)
    }
)

out_dir = ROOT / "work" / "T2M_output"
os.makedirs(out_dir, exist_ok=True)
nc_file = os.path.join(out_dir, "T2M_1km_kriging.nc")
ds.to_netcdf(nc_file)

print("NetCDF 已輸出:", nc_file)
print("T2M shape:", T_grid.shape)
print("T2M min/max:", np.nanmin(T_grid), np.nanmax(T_grid))





import numpy as np
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from shapely import contains_xy
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


# -----------------------------
# 1. 讀取 NetCDF
# -----------------------------
nc_file = ROOT / "work" / "T2M_output" / "T2M_1km_kriging.nc"
ds = xr.open_dataset(nc_file)

T = ds["T2M"].values
x = ds["x"].values
y = ds["y"].values

xx, yy = np.meshgrid(x, y)

print("T2M min/max:", np.nanmin(T), np.nanmax(T))
print("X range:", x.min(), x.max())
print("Y range:", y.min(), y.max())

# -----------------------------
# 2. 讀取台灣行政區
# -----------------------------
county = gpd.read_file(
    DATA_DIR / "counties" / "COUNTY_MOI_1130718.shp"
).to_crs("EPSG:3826")

town = gpd.read_file(
    DATA_DIR / "township" / "TOWN_MOI_1111118.shp"
).to_crs("EPSG:3826")

# -----------------------------
# 3. 建立裁切遮罩（只保留台灣本島）
# -----------------------------
taiwan_union = county.geometry.union_all()
mask = contains_xy(taiwan_union, xx, yy)
T_masked = np.where(mask, T, np.nan)
print("裁切後有效格點:", np.isfinite(T_masked).sum())

# -----------------------------
# 4. 自訂色階
# -----------------------------
TEMP_COLORS = {-2: '#117388', -1: '#207e92', 0: '#2e899c', 1: '#3d93a6',
               2: '#4c9eb0', 3: '#5ba9ba', 4: '#69b4c4', 5: '#78bfce',
               6: '#87cad8', 7: '#96d4e2', 8: '#a4dfec', 9: '#b3eaf6',
               10: '#ccf8fd', 11: '#0c924b', 12: '#1d9a51', 13: '#2fa257',
               14: '#40a95e', 15: '#51b164', 16: '#62b96a', 17: '#74c170',
               18: '#85c876', 19: '#96d07c', 20: '#a7d883', 21: '#b9e089',
               22: '#cae78f', 23: '#cae78f', 24: '#f4f4c3', 25: '#f7e78a',
               26: '#f4d576', 27: '#f1c362', 28: '#eeb14e', 29: '#ea9e3a',
               30: '#e78c26', 31: '#e07b03', 32: '#ed5138', 33: '#ed1759',
               34: '#ad053a', 35: '#780101', 36: '#9c68ad'}

levels = sorted(TEMP_COLORS.keys())
colors = [TEMP_COLORS[k] for k in levels]
cmap = ListedColormap(colors)
norm = BoundaryNorm(levels + [levels[-1]+1], cmap.N)

# -----------------------------
# 5. 繪圖
# -----------------------------
fig, ax = plt.subplots(figsize=(10,12))

pcm = ax.pcolormesh(xx, yy, T_masked, shading="nearest", cmap=cmap, norm=norm)

# 繪製邊界
county.boundary.plot(ax=ax, color="black", linewidth=1)
town.boundary.plot(ax=ax, color="gray", linewidth=0.4)

# 自動裁切到台灣本島
xmin, ymin, xmax, ymax = np.nanmin(xx[mask]), np.nanmin(yy[mask]), np.nanmax(xx[mask]), np.nanmax(yy[mask])
ax.set_xlim(1.390e5, 3.591e5)       # X 軸範圍
ax.set_ylim(2.3977e6, 2.8184e6)    # Y 軸範圍

cax = inset_axes(
    ax,
    width="3%",
    height="60%",
    loc="center left",
    bbox_to_anchor=(1.05, 0., 1, 1),   # 關鍵：X > 1 才會往右推出主圖
    bbox_transform=ax.transAxes,
    borderpad=0
)

cbar = plt.colorbar(pcm, cax=cax)
cbar.set_label("Temperature (°C)", fontsize=11)
cbar.ax.tick_params(labelsize=9)
ax.set_title(
    "Taiwan Hourly 2-m Temperature Distribution",
    fontsize=16
)

ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("")
ax.set_ylabel("")

for spine in ax.spines.values():
    spine.set_visible(False)

plt.tight_layout()
fig.canvas.draw()

# -----------------------------
# 6. 輸出圖片
# -----------------------------
out_png = OUTPUT_DIR / f"tempkring_{STAMP}_uk.png"
plt.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
plt.close()

print("圖片已輸出:", out_png)

# Keep a single metadata index containing only the latest seven days.
metadata_path = OUTPUT_DIR / "metajson.json"
try:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else []
except (json.JSONDecodeError, OSError):
    metadata = []
cutoff = RUN_TIME - timedelta(days=7)
metadata = [item for item in metadata if datetime.fromisoformat(item["timestamp"]) >= cutoff]
metadata.append({"timestamp": RUN_TIME.isoformat(), "file": Path(out_png).name, "kind": "uk"})
metadata.sort(key=lambda item: item["timestamp"])
metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
for image in OUTPUT_DIR.glob("tempkring_*.png"):
    try:
        image_time = datetime.strptime("_".join(image.name.split("_")[1:7]), "%Y_%m_%d_%H_%M_%S").replace(tzinfo=timezone.utc)
        if image_time < cutoff:
            image.unlink()
    except (ValueError, OSError):
        pass

