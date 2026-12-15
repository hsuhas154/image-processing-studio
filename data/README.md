# Data

Nothing in this folder is committed except this file.

| Folder | Content |
|--------|---------|
| `raw/` | Delivered satellite products, unmodified, one folder each. |
| `processed/<sensor>/` | Co-located PAN/MS tile pairs cut from `raw/` (GeoTIFF plus JSON metadata). |
| `processed/filtered/`, `processed/pansharpened/` | Whole scenes written by `scripts/filter_scene.py` and `scripts/pansharpen_scene.py`. |
| `processed/app_runs/` | Results saved from the app. |

Everything under `processed/` can be made again from `raw/`.

## Supported sensors

Defined in [`configs/sensors.yaml`](../configs/sensors.yaml); new sensors are added there
without code changes (a commented template is included).

| Sensor key | Product to download | High resolution | Low resolution | Ratio | Reflectance from |
|------------|---------------------|-----------------|----------------|-------|------------------|
| `spot6_7` | Airbus SPOT 6/7 primary or ortho, JP2 | PAN 1.5 m | R, G, B, NIR 6 m | 4 | fixed x 10000 |
| `pleiades_neo` | Airbus Pleiades Neo, JP2 | PAN 0.3 m | R, G, B, NIR, red edge, deep blue 1.2 m | 4 | fixed x 10000 |
| `landsat8_9_oli` | Landsat 8/9 Collection 2 **Level-1** (Level-2 has no PAN band) | PAN (band 8) 15 m | bands 1 to 7, 30 m | 2 | `*_MTL.txt` |
| `landsat7_etm` | Landsat 7 Collection 2 **Level-1** | PAN (band 8) 15 m | bands 1 to 5 and 7, 30 m | 2 | `*_MTL.txt` |
| `sentinel2_l1c` | Sentinel-2 Level-1C SAFE folder | synthetic PAN from B02, B03, B04, B08 (10 m) | B05, B06, B07, B8A, B11, B12 (20 m) | 2 | `MTD_MSIL1C.xml` |
| `sentinel2_l2a` | Sentinel-2 Level-2A SAFE folder | synthetic PAN from B02, B03, B04, B08 (10 m) | B05, B06, B07, B8A, B11, B12 (20 m) | 2 | `MTD_MSIL2A.xml` |

Sentinel-2 has no panchromatic band: its four 10 m bands are averaged into a synthetic PAN, which
is used to sharpen the six 20 m bands to 10 m. Products must be unzipped. Multi-tile deliveries
(Airbus `R1C2`, `R2C1`, ... files) are not supported directly; use a single-tile product or
mosaic the tiles first.

## Where to get products

* **Landsat 8/9 and Landsat 7**: free from the USGS, for example through
  [EarthExplorer](https://earthexplorer.usgs.gov/) (Collection 2 Level-1, all bands).
* **Sentinel-2**: free from the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/)
  (Level-1C or Level-2A, the whole SAFE folder).
* **SPOT 6/7 and Pleiades Neo**: commercial products from Airbus; Airbus also offers sample
  products. Check the licence before publishing anything made from them.

The folder's name does not matter: the sensor is recognised from the files inside it.

## Products in this workspace

| Folder under `raw/` | Sensor key | Scene |
|---------------------|------------|-------|
| `spot6_la_crau_2024/` | `spot6_7` | SPOT 6 ortho, La Crau (France), 2024-04-21 |
| `pleiades_neo4_2024/` | `pleiades_neo` | Pleiades Neo 4, sensor geometry, 2024-01-24 |
| `landsat8_la_crau_2024/` | `landsat8_9_oli` | Landsat 8 OLI, path 196 row 30, Level-1, 2024-05-09 |
| `sentinel2_l1c_la_crau_2024/` | `sentinel2_l1c` | Sentinel-2B, tile 31TFJ, Level-1C, 2024-04-21 |

All four cover La Crau, near Salon-de-Provence; Pleiades Neo overlaps the northern part of the SPOT
scene.

JPEG 2000 files need a GDAL build with the JP2OpenJPEG driver (provided by the conda-forge
packages in `environment.yml`).

## Cutting tiles

```bash
python scripts/make_tiles.py --product-dir data/raw/<product>
```

cuts a tile at the middle of the scene; the sensor is recognised from the product's files. The
tiles the notebooks use come from the four products above:

```bash
python scripts/make_tiles.py --product-dir data/raw/spot6_la_crau_2024
python scripts/make_tiles.py --product-dir data/raw/pleiades_neo4_2024
python scripts/make_tiles.py --product-dir data/raw/landsat8_la_crau_2024 --center 2249 4582
python scripts/make_tiles.py --product-dir data/raw/sentinel2_l1c_la_crau_2024 --size 384 --center 3409 3512
```

Options: `--size` (MS tile side, default 256: a 1024 x 1024 PAN tile at ratio 4, 512 x 512 at
ratio 2), `--center ROW COL` (repeatable), `--random N --seed S`, `--max-nodata` (share of empty MS
pixels allowed), `--sensor` (when the files fit more than one definition).

Each tile pair is written to `processed/<sensor>/` as `<name>_pan.tif`, `<name>_ms.tif` and
`<name>.json` (plus `<name>_hr.tif` with the 10 m bands for Sentinel-2). The JSON records the
windows, band names, radiometric coefficients and `ms_center_offset_pan_px`: in SPOT and Pleiades
products MS pixel centres coincide with PAN pixel centres, so MS pixels are offset by half a PAN
pixel from an edge-aligned grid; Landsat and Sentinel-2 grids are edge-aligned (offset 0).
Pan-sharpening uses this value to interpolate MS onto the PAN grid without a spatial shift.
