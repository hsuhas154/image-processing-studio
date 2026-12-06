# Data

Nothing in this folder is committed except this file.

| Folder | Content |
|--------|---------|
| `raw/` | Delivered satellite products, unmodified. |
| `processed/` | Co-located PAN/MS tile pairs cut from `raw/` (GeoTIFF plus JSON metadata). |

## Products used

| Folder under `raw/` | Sensor | PAN | MS | Ratio |
|---------------------|--------|-----|----|-------|
| `spot6_la_crau_2024/` | SPOT 6, ortho product, La Crau (France), 2024-04-21 | 1.5 m | 6 m: red, green, blue, NIR | 4 |
| `pleiades_neo4_2024/` | Pleiades Neo 4, sensor geometry, 2024-01-24 | 0.3 m | 1.2 m: red, green, blue, NIR, red edge, deep blue | 4 |

Both are Airbus sample products delivered as JPEG 2000 (`.JP2`) files storing top-of-atmosphere
reflectance x 10000 as `uint16`. Reading them needs a GDAL build with the JP2OpenJPEG driver
(provided by the conda-forge packages in `environment.yml`). Sensor file patterns and band order
are defined in [`configs/sensors.yaml`](../configs/sensors.yaml).

## Cutting tiles

```bash
python scripts/make_tiles.py --sensor spot6 --product-dir data/raw/spot6_la_crau_2024
python scripts/make_tiles.py --sensor pleiades_neo --product-dir data/raw/pleiades_neo4_2024
```

Options: `--size` (MS tile size, default 256, giving a 1024 x 1024 PAN tile), `--center ROW COL`
(repeatable), `--random N --seed S`, `--max-nodata` (fraction of empty MS pixels allowed).

Each tile pair is written to `processed/<sensor>/` as `<name>_pan.tif`, `<name>_ms.tif` and
`<name>.json`. The JSON records the windows, band names and `ms_center_offset_pan_px`: in both
products MS pixel centres coincide with PAN pixel centres, so MS pixels are offset by half a PAN
pixel from an edge-aligned grid. Pan-sharpening uses this value to interpolate MS onto the PAN
grid without a spatial shift.
