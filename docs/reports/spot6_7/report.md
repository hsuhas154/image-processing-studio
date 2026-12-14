# Analysis-ready product: spot6_la_crau_2024

SPOT 6/7: 1.5 m panchromatic, 6 m four-band multispectral. Region: 512 x 512 MS pixels from row 1308, column 1387. Processed in 9 s.

![Overview](figures/overview.jpg)

![Zoom](figures/zoom.jpg)

## What each stage found

| Stage | Question | Result | Finding | Seconds |
|---|---|---|---|---|
| S1 Inspect | Is the data's range used, and is any of it saturated or missing? | done | 5 bands with at least 796 different levels; at most 0.00% of a band sits at its highest value. | 0.2 |
| S2 Stripes | Does the PAN carry a periodic pattern from the instrument? | not needed | No periodic pattern stands out from the scene. | 0.5 |
| S3 Blur | How blurred are the images, and does deblurring the PAN help? | not needed | The MS image is the PAN blurred by 3.50 PAN pixels (0.023 of the contrast is left at its finest period). The delivered PAN is already deblurred. | 1.4 |
| S4 Align | Do all bands and the PAN show the same ground in the same pixel? | not needed | Largest shift: nir, 0.14 MS pixels: below the 0.2 that matters. | 0.8 |
| S5 Sharpen | What do the bands look like at the PAN's resolution? | done | 4 bands brought to 2048 x 2048 pixels with 'MTF filter, regression', 4 times finer than delivered. Overshoot below zero beside bright edges (0.037% of the values) was set to 0. | 2.3 |
| S6 Present | What is the best image for a person to look at? | done | red, green, blue stretched to their middle 98% and boosted by 1.5 beyond 0.15 cycles per pixel. For display only. | 0.3 |
| S7 Use | Does sharpening help what comes after: vegetation maps and matching? | done | In the test with a known answer, 48% of its keypoints are found again after sharpening, 2% without. The NDVI error is 0.037, 0.050 without. | 1.0 |
| S8 Score | How good is the product, in numbers? | done | ERGAS 2.25 against 6.94 for plain interpolation, spectral angle 2.19 against 2.76 degrees; fine detail correlates 0.999 with the PAN's, and degrading the result gives the delivered image back with an ERGAS of 1.03. | 2.9 |

Stages 2 to 4 correct the data only when their measurement asks for it. Stage 6 makes a picture for people: nothing is measured on it.

![Checks](figures/checks.jpg)

## Scores

*Reduced* scores come from a degraded copy of the region whose right answer is the delivered MS image; *full* scores check the product itself, without a right answer.

| Scale | Score | Meaning | Best | Interpolated | Sharpened |
|---|---|---|---|---|---|
| reduced | ERGAS | relative error of all bands | low | 6.944 | 2.247 |
| reduced | SAM | spectral angle, degrees | low | 2.758 | 2.194 |
| reduced | Q | local agreement | high | 0.645 | 0.945 |
| reduced | sCC | agreement of fine detail | high | 0.158 | 0.777 |
| reduced | NDVI error | mean error of the vegetation index | low | 0.050 | 0.036 |
| full | QNR | relations between bands and PAN kept | high | 0.693 | 0.818 |
| full | detail | correlation of fine detail with the PAN's | high | 0.113 | 0.999 |
| full | consistency | ERGAS of the degraded result against the delivery | low | 2.174 | 1.033 |

## Damage and repair

A periodic pattern of 8% of the PAN's spread was added, and the band `red` displaced by +0.6 (down) and -0.4 (right) MS pixels. The pipeline found:

* Removed 1 pattern, the strongest with an amplitude of 8.05% of the PAN's spread and a period of 7.67 pixels.
* Largest shift: red, 0.67 MS pixels. Moved back: red. Measured displacement: `red` +0.53, -0.41.

![Damage and repair](figures/damage_test.jpg)

| Against the clean result | ERGAS | SAM | PSNR | displaced band PSNR |
|---|---|---|---|---|
| not corrected | 2.29 | 1.44 | 49.18 | 43.95 |
| corrected | 0.21 | 0.12 | 70.19 | 64.22 |
