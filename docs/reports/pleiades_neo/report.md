# Analysis-ready product: pleiades_neo4_2024

Pleiades Neo: 0.3 m panchromatic, 1.2 m six-band multispectral. Region: 512 x 512 MS pixels from row 3584, column 5608. Processed in 14 s.

![Overview](figures/overview.jpg)

![Zoom](figures/zoom.jpg)

## What each stage found

| Stage | Question | Result | Finding | Seconds |
|---|---|---|---|---|
| S1 Inspect | Is the data's range used, and is any of it saturated or missing? | done | 7 bands with at least 641 different levels; at most 0.00% of a band sits at its highest value. | 0.2 |
| S2 Stripes | Does the PAN carry a periodic pattern from the instrument? | not needed | No periodic pattern stands out from the scene. | 0.5 |
| S3 Blur | How blurred are the images, and does deblurring the PAN help? | not needed | The MS image is the PAN blurred by 1.99 PAN pixels (0.294 of the contrast is left at its finest period). The delivered PAN is already deblurred. | 2.9 |
| S4 Align | Do all bands and the PAN show the same ground in the same pixel? | not needed | Largest shift: nir, 0.02 MS pixels: below the 0.2 that matters. | 1.3 |
| S5 Sharpen | What do the bands look like at the PAN's resolution? | done | 6 bands brought to 2048 x 2048 pixels with 'MTF filter, regression', 4 times finer than delivered. Overshoot below zero beside bright edges (0.026% of the values) was set to 0. | 3.0 |
| S6 Present | What is the best image for a person to look at? | done | red, green, blue stretched to their middle 98% and boosted by 1.5 beyond 0.15 cycles per pixel. For display only. | 0.3 |
| S7 Use | Does sharpening help what comes after: vegetation maps and matching? | done | In the test with a known answer, 79% of its keypoints are found again after sharpening, 10% without. The NDVI error is 0.058, 0.043 without. | 0.6 |
| S8 Score | How good is the product, in numbers? | done | ERGAS 2.20 against 5.48 for plain interpolation, spectral angle 3.29 against 3.29 degrees; fine detail correlates 0.998 with the PAN's, and degrading the result gives the delivered image back with an ERGAS of 0.76. | 5.2 |

Stages 2 to 4 correct the data only when their measurement asks for it. Stage 6 makes a picture for people: nothing is measured on it.

![Checks](figures/checks.jpg)

## Scores

*Reduced* scores come from a degraded copy of the region whose right answer is the delivered MS image; *full* scores check the product itself, without a right answer.

| Scale | Score | Meaning | Best | Interpolated | Sharpened |
|---|---|---|---|---|---|
| reduced | ERGAS | relative error of all bands | low | 5.483 | 2.196 |
| reduced | SAM | spectral angle, degrees | low | 3.286 | 3.293 |
| reduced | Q | local agreement | high | 0.773 | 0.918 |
| reduced | sCC | agreement of fine detail | high | 0.158 | 0.856 |
| reduced | NDVI error | mean error of the vegetation index | low | 0.043 | 0.058 |
| full | QNR | relations between bands and PAN kept | high | 0.894 | 0.798 |
| full | detail | correlation of fine detail with the PAN's | high | 0.147 | 0.998 |
| full | consistency | ERGAS of the degraded result against the delivery | low | 1.552 | 0.755 |

## Damage and repair

A periodic pattern of 8% of the PAN's spread was added, and the band `red` displaced by +0.6 (down) and -0.4 (right) MS pixels. The pipeline found:

* Removed 1 pattern, the strongest with an amplitude of 8.09% of the PAN's spread and a period of 7.67 pixels.
* Largest shift: red, 0.69 MS pixels. Moved back: red. Measured displacement: `red` +0.57, -0.40.

![Damage and repair](figures/damage_test.jpg)

| Against the clean result | ERGAS | SAM | PSNR | displaced band PSNR |
|---|---|---|---|---|
| not corrected | 1.92 | 1.53 | 51.26 | 43.99 |
| corrected | 0.20 | 0.15 | 71.24 | 63.70 |
