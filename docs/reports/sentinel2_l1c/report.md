# Analysis-ready product: sentinel2_l1c_la_crau_2024

Sentinel-2 L1C: 10 m bands (synthetic PAN) sharpen the 20 m bands. Region: 512 x 512 MS pixels from row 3153, column 3256. Processed in 9 s.

![Overview](figures/overview.jpg)

![Zoom](figures/zoom.jpg)

## What each stage found

| Stage | Question | Result | Finding | Seconds |
|---|---|---|---|---|
| S1 Inspect | Is the data's range used, and is any of it saturated or missing? | done | 7 bands with at least 3139 different levels; at most 0.00% of a band sits at its highest value. | 0.1 |
| S2 Stripes | Does the PAN carry a periodic pattern from the instrument? | not needed | No periodic pattern stands out from the scene. | 0.3 |
| S3 Blur | How blurred are the images, and does deblurring the PAN help? | not needed | The MS image is the PAN blurred by 0.89 PAN pixels (0.372 of the contrast is left at its finest period). The PAN was not deblurred: deblurring it changes the error of sharpening by +7.2% (ERGAS 3.30 to 3.54) and consistency from 1.36 to 1.62. | 3.2 |
| S4 Align | Do all bands and the PAN show the same ground in the same pixel? | not needed | Largest shift: swir2, 0.03 MS pixels: below the 0.2 that matters. | 1.1 |
| S5 Sharpen | What do the bands look like at the PAN's resolution? | done | 6 bands brought to 1024 x 1024 pixels with 'MTF filter, regression', 2 times finer than delivered. Overshoot below zero beside bright edges (0.000% of the values) was set to 0. | 0.7 |
| S6 Present | What is the best image for a person to look at? | done | red, green, blue stretched to their middle 98% and boosted by 1.5 beyond 0.15 cycles per pixel. For display only. | 0.1 |
| S7 Use | Does sharpening help what comes after: vegetation maps and matching? | done | In the test with a known answer, 69% of its keypoints are found again after sharpening, 37% without. NDVI comes from bands delivered at full resolution. | 2.3 |
| S8 Score | How good is the product, in numbers? | done | ERGAS 3.30 against 5.10 for plain interpolation, spectral angle 2.11 against 2.06 degrees; fine detail correlates 0.970 with the PAN's, and degrading the result gives the delivered image back with an ERGAS of 1.36. | 1.2 |

Stages 2 to 4 correct the data only when their measurement asks for it. Stage 6 makes a picture for people: nothing is measured on it.

![Checks](figures/checks.jpg)

## Scores

*Reduced* scores come from a degraded copy of the region whose right answer is the delivered MS image; *full* scores check the product itself, without a right answer.

| Scale | Score | Meaning | Best | Interpolated | Sharpened |
|---|---|---|---|---|---|
| reduced | ERGAS | relative error of all bands | low | 5.101 | 3.304 |
| reduced | SAM | spectral angle, degrees | low | 2.058 | 2.110 |
| reduced | Q | local agreement | high | 0.893 | 0.957 |
| reduced | sCC | agreement of fine detail | high | 0.516 | 0.781 |
| full | QNR | relations between bands and PAN kept | high | 0.985 | 0.855 |
| full | detail | correlation of fine detail with the PAN's | high | 0.339 | 0.970 |
| full | consistency | ERGAS of the degraded result against the delivery | low | 1.984 | 1.355 |

## Damage and repair

A periodic pattern of 8% of the PAN's spread was added, and the band `red_edge1` displaced by +0.6 (down) and -0.4 (right) MS pixels. The pipeline found:

* Removed 1 pattern, the strongest with an amplitude of 8.40% of the PAN's spread and a period of 7.67 pixels.
* Largest shift: red_edge1, 0.73 MS pixels. Moved back: red_edge1. Measured displacement: `red_edge1` +0.61, -0.40.

![Damage and repair](figures/damage_test.jpg)

| Against the clean result | ERGAS | SAM | PSNR | displaced band PSNR |
|---|---|---|---|---|
| not corrected | 2.39 | 1.09 | 47.67 | 40.75 |
| corrected | 0.24 | 0.11 | 66.99 | 61.50 |
