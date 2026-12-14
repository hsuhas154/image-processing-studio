# Analysis-ready product: landsat8_la_crau_2024

Landsat 8/9 OLI Collection 2 Level-1: 15 m panchromatic, 30 m multispectral. Region: 512 x 512 MS pixels from row 1993, column 4326. Processed in 11 s.

![Overview](figures/overview.jpg)

![Zoom](figures/zoom.jpg)

## What each stage found

| Stage | Question | Result | Finding | Seconds |
|---|---|---|---|---|
| S1 Inspect | Is the data's range used, and is any of it saturated or missing? | done | 8 bands with at least 4954 different levels; at most 0.00% of a band sits at its highest value. | 0.1 |
| S2 Stripes | Does the PAN carry a periodic pattern from the instrument? | not needed | No periodic pattern stands out from the scene. | 0.3 |
| S3 Blur | How blurred are the images, and does deblurring the PAN help? | not needed | The MS image is the PAN blurred by 0.85 PAN pixels (0.413 of the contrast is left at its finest period). The PAN was not deblurred: deblurring it changes the error of sharpening by +4.3% (ERGAS 2.99 to 3.12) and consistency from 1.39 to 1.66. | 3.7 |
| S4 Align | Do all bands and the PAN show the same ground in the same pixel? | not needed | Largest shift: nir, 0.01 MS pixels: below the 0.2 that matters. | 2.4 |
| S5 Sharpen | What do the bands look like at the PAN's resolution? | done | 7 bands brought to 1024 x 1024 pixels with 'MTF filter, regression', 2 times finer than delivered. Overshoot below zero beside bright edges (0.003% of the values) was set to 0. | 0.8 |
| S6 Present | What is the best image for a person to look at? | done | red, green, blue stretched to their middle 98% and boosted by 1.5 beyond 0.15 cycles per pixel. For display only. | 0.1 |
| S7 Use | Does sharpening help what comes after: vegetation maps and matching? | done | In the test with a known answer, 65% of its keypoints are found again after sharpening, 38% without. The NDVI error is 0.024, 0.038 without. | 2.0 |
| S8 Score | How good is the product, in numbers? | done | ERGAS 2.99 against 5.91 for plain interpolation, spectral angle 2.17 against 2.87 degrees; fine detail correlates 0.869 with the PAN's, and degrading the result gives the delivered image back with an ERGAS of 1.39. | 1.5 |

Stages 2 to 4 correct the data only when their measurement asks for it. Stage 6 makes a picture for people: nothing is measured on it.

![Checks](figures/checks.jpg)

## Scores

*Reduced* scores come from a degraded copy of the region whose right answer is the delivered MS image; *full* scores check the product itself, without a right answer.

| Scale | Score | Meaning | Best | Interpolated | Sharpened |
|---|---|---|---|---|---|
| reduced | ERGAS | relative error of all bands | low | 5.915 | 2.990 |
| reduced | SAM | spectral angle, degrees | low | 2.874 | 2.172 |
| reduced | Q | local agreement | high | 0.867 | 0.965 |
| reduced | sCC | agreement of fine detail | high | 0.445 | 0.800 |
| reduced | NDVI error | mean error of the vegetation index | low | 0.038 | 0.024 |
| full | QNR | relations between bands and PAN kept | high | 0.920 | 0.952 |
| full | detail | correlation of fine detail with the PAN's | high | 0.326 | 0.869 |
| full | consistency | ERGAS of the degraded result against the delivery | low | 2.392 | 1.391 |

## Damage and repair

A periodic pattern of 8% of the PAN's spread was added, and the band `coastal` displaced by +0.6 (down) and -0.4 (right) MS pixels. The pipeline found:

* Removed 1 pattern, the strongest with an amplitude of 8.27% of the PAN's spread and a period of 7.67 pixels.
* Largest shift: coastal, 0.72 MS pixels. Moved back: coastal. Measured displacement: `coastal` +0.60, -0.40.

![Damage and repair](figures/damage_test.jpg)

| Against the clean result | ERGAS | SAM | PSNR | displaced band PSNR |
|---|---|---|---|---|
| not corrected | 1.05 | 0.54 | 56.44 | 48.21 |
| corrected | 0.13 | 0.06 | 74.51 | 66.41 |
