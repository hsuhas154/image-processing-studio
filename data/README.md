# Data

Nothing in this folder is committed except this file.

| Folder | Content |
|--------|---------|
| `raw/` | Delivered satellite products, unmodified. |
| `processed/` | Co-located PAN/MS tile pairs cut from `raw/` (GeoTIFF plus JSON metadata). |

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

## Products in this workspace

| Folder under `raw/` | Sensor key | Scene |
|---------------------|------------|-------|
| `spot6_la_crau_2024/` | `spot6_7` | SPOT 6 ortho, La Crau (France), 2024-04-21 |
| `pleiades_neo4_2024/` | `pleiades_neo` | Pleiades Neo 4, sensor geometry, 2024-01-24 |

JPEG 2000 files need a GDAL build with the JP2OpenJPEG driver (provided by the conda-forge
packages in `environment.yml`).

## Cutting tiles

```bash
python scripts/make_tiles.py --sensor spot6_7 --product-dir data/raw/spot6_la_crau_2024
python scripts/make_tiles.py --sensor pleiades_neo --product-dir data/raw/pleiades_neo4_2024
```

Options: `--size` (MS tile size, default 256, giving a 1024 x 1024 PAN tile), `--center ROW COL`
(repeatable), `--random N --seed S`, `--max-nodata` (fraction of empty MS pixels allowed).

Each tile pair is written to `processed/<sensor>/` as `<name>_pan.tif`, `<name>_ms.tif` and
`<name>.json` (plus `<name>_hr.tif` with the 10 m bands for Sentinel-2). The JSON records the
windows, band names, radiometric coefficients and `ms_center_offset_pan_px`: in SPOT and Pleiades
products MS pixel centres coincide with PAN pixel centres, so MS pixels are offset by half a PAN
pixel from an edge-aligned grid; Landsat and Sentinel-2 grids are edge-aligned (offset 0).
Pan-sharpening uses this value to interpolate MS onto the PAN grid without a spatial shift.
