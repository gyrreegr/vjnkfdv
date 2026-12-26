import os
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import numpy as np
import xarray as xr
import pyproj
import rasterio
from rasterio.warp import reproject, Resampling
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'images'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TIME = datetime.now(timezone.utc)
STAMP = RUN_TIME.strftime('%Y_%m_%d_%H_%M_%S')
import csv
from scipy.spatial.distance import cdist

RD = 287.05          # dry-air gas constant (J kg-1 K-1)
CP = 1004.0          # dry-air specific heat at constant pressure (J kg-1 K-1)
G = 9.80665          # gravitational acceleration (m s-2)
LAPSE_RATE = 0.0065  # standard tropospheric lapse rate (K m-1)
P0_HPA = 1000.0      # reference pressure for potential temperature (hPa)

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

# station.csv 提供固定測站的標準位置與高度；即時 JSON 未列入該清單的站
# 則沿用 JSON 中的 WGS84 位置與高度。
station_csv = DATA_DIR / "station.csv"
station_meta = {}
if station_csv.exists():
    with open(station_csv, "r", encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        for row in rows:
            try:
                station_meta[row["站號"].strip()] = (
                    float(row["經度"]), float(row["緯度"]), float(row["海拔高度(m)"])
                )
            except (KeyError, TypeError, ValueError):
                continue

lats, lons, temps, elevs, pressures = [], [], [], [], []
csv_matched = 0

for st in stations:
    try:
        # WGS84 座標
        coords = st["GeoInfo"]["Coordinates"]
        wgs84 = [c for c in coords if c["CoordinateName"]=="WGS84"][0]
        lat = float(wgs84["StationLatitude"])
        lon = float(wgs84["StationLongitude"])

        # 溫度
        t = float(st["WeatherElement"]["AirTemperature"])
        p = float(st["WeatherElement"]["AirPressure"])

        # 海拔
        z = float(st["GeoInfo"].get("StationAltitude", 0))
        if st["StationId"] in station_meta:
            lon, lat, z = station_meta[st["StationId"]]
            csv_matched += 1

        # 排除缺值及不合理溫度、測站氣壓。
        if -20 <= t <= 50 and 500 <= p <= 1100:
            lats.append(lat)
            lons.append(lon)
            temps.append(t)
            elevs.append(z)
            pressures.append(p)
    except Exception as e:
        print("跳過測站:", st.get("StationName","?"), e)
        continue

lats = np.array(lats)
lons = np.array(lons)
temps = np.array(temps)
elevs = np.array(elevs)
pressures = np.array(pressures)
print("有效測站數:", len(temps))
print("套用 station.csv 測站位置數:", csv_matched)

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
# 5. 氣溫轉位溫，測站氣壓換算成海平面參考氣壓
# -----------------------------
# theta = T * (1000 hPa / p)^kappa。站壓先依測站高度及實測溫度，
# 以 hypsometric/lapse-rate 關係折算至海平面，供後續空間內插。
kappa = RD / CP
temp_k = temps + 273.15
theta_stations = temp_k * (P0_HPA / pressures) ** kappa
exponent = G / (RD * LAPSE_RATE)
station_t0 = temp_k + LAPSE_RATE * elevs
if np.any(station_t0 <= 0) or np.any(temp_k <= 0):
    raise ValueError("測站溫度或高度無法用於氣壓高度換算")
pressure_msl = pressures * (station_t0 / temp_k) ** exponent

# 6. 以反距離平方權重法 (IDW, p=2) 同時內插位溫及海平面氣壓。
# 分批處理格點，避免一次建立「全網格 × 全測站」的大型矩陣。
station_xy = np.column_stack([x_proj, y_proj])
station_values = np.column_stack([theta_stations, pressure_msl, temp_k])
flat_xy = np.column_stack([grid_x.ravel(), grid_y.ravel()])
flat_result = np.empty((flat_xy.shape[0], 3), dtype=np.float64)
chunk_size = 2048
print("開始分批 IDW 插值位溫與海平面氣壓...")

for start in range(0, flat_xy.shape[0], chunk_size):
    end = min(start + chunk_size, flat_xy.shape[0])
    distances = cdist(flat_xy[start:end], station_xy)
    exact = distances <= 1e-8
    has_exact = exact.any(axis=1)
    weights = np.zeros_like(distances)
    np.power(distances, -2, out=weights, where=distances > 1e-8)
    weight_sum = weights.sum(axis=1)
    rows = ~has_exact
    flat_result[start:end][rows] = (
        weights[rows] @ station_values / weight_sum[rows, None]
    )
    if has_exact.any():
        exact_row, exact_station = np.where(exact)
        flat_result[start + exact_row] = station_values[exact_station]

theta_grid = flat_result[:, 0].reshape(ny, nx)
pressure_msl_grid = flat_result[:, 1].reshape(ny, nx)

# 7. 將內插位溫依格點 DEM 海拔與估計地面氣壓轉回地面氣溫。
# 海平面氣壓轉換使用分層大氣公式；迭代更新溫度以計算 hypsometric
# 氣壓層平均溫度。這裡 AirPressure 視為測站氣壓 (hPa)，不是海平面氣壓。
temperature_guess_k = flat_result[:, 2].reshape(ny, nx)
for _ in range(3):
    t0_grid = temperature_guess_k + LAPSE_RATE * dem_filled
    pressure_grid = pressure_msl_grid * np.maximum(
        temperature_guess_k / t0_grid, 1e-6
    ) ** exponent
    temperature_guess_k = theta_grid * (pressure_grid / P0_HPA) ** kappa

T_grid = (temperature_guess_k - 273.15).astype(np.float32)
print("IDW 位溫及氣壓還原完成")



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
nc_file = os.path.join(out_dir, "T2M_1km_potential_temperature_idw.nc")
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
nc_file = ROOT / "work" / "T2M_output" / "T2M_1km_potential_temperature_idw.nc"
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
out_png = OUTPUT_DIR / f"tempkring_{STAMP}_cwa.png"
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
metadata.append({"timestamp": RUN_TIME.isoformat(), "file": Path(out_png).name, "kind": "cwa"})
metadata.sort(key=lambda item: item["timestamp"])
metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
for image in OUTPUT_DIR.glob("tempkring_*.png"):
    try:
        image_time = datetime.strptime("_".join(image.name.split("_")[1:7]), "%Y_%m_%d_%H_%M_%S").replace(tzinfo=timezone.utc)
        if image_time < cutoff:
            image.unlink()
    except (ValueError, OSError):
        pass

