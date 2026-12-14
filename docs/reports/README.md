# Reports of the analysis-ready pipeline

One run for each sensor, as the pipeline wrote it. ERGAS is the relative error over all bands (0 is best): the first two columns against the known answer of a degraded copy, the last two against the undamaged result.

| Report | Region, MS pixels | ERGAS, interpolated | ERGAS, sharpened | Damaged, not corrected | Damaged, corrected |
|---|---|---|---|---|---|
| [landsat8_la_crau_2024](landsat8_9_oli/report.md) | 512 x 512 from row 1993, column 4326 | 5.91 | 2.99 | 1.05 | 0.13 |
| [pleiades_neo4_2024](pleiades_neo/report.md) | 512 x 512 from row 3584, column 5608 | 5.48 | 2.20 | 1.92 | 0.20 |
| [sentinel2_l1c_la_crau_2024](sentinel2_l1c/report.md) | 512 x 512 from row 3153, column 3256 | 5.10 | 3.30 | 2.39 | 0.24 |
| [spot6_la_crau_2024](spot6_7/report.md) | 512 x 512 from row 1308, column 1387 | 6.94 | 2.25 | 2.29 | 0.21 |

Each folder also holds all scores (`scores.csv`), the settings (`config.yaml`) and the complete record of the run (`run.json`). The GeoTIFF products are too large for the repository. With the satellite data in place, they are made again by:

```bash
python -m ipstudio.pipeline data/raw/<product> --window <row> <column> --damage-test
```

For example, these commands make the reports above again:

```bash
python -m ipstudio.pipeline data/raw/landsat8_la_crau_2024 --window 1993 4326 --damage-test
python -m ipstudio.pipeline data/raw/pleiades_neo4_2024 --window 3584 5608 --damage-test
python -m ipstudio.pipeline data/raw/sentinel2_l1c_la_crau_2024 --window 3153 3256 --damage-test
python -m ipstudio.pipeline data/raw/spot6_la_crau_2024 --window 1308 1387 --damage-test
```

Without `--window`, the pipeline takes the middle of the scene, or a complete region elsewhere when the middle has missing data. `--full-scene` also sharpens the whole scene.
