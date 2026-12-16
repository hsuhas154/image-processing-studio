# Algorithm notes

The mathematics behind the studio's methods, with the implementation choices that matter. Each
section names the module that implements it; the module's docstring has the details and the
references. Why the pipeline uses which method is in [methodology.md](methodology.md); the
measurements that decided are in [experiments.md](experiments.md).

**Conventions.** Images are arrays `(rows, columns)` or `(rows, columns, bands)`. Frequencies are
in **cycles per pixel**, from $-0.5$ to $0.5$ (Nyquist), so a filter means the same on a 512-pixel
tile and on a 40 000-pixel scene. $D(u, v) = \sqrt{u^2 + v^2}$ is the distance from DC. All
radiometric work is in reflectance.

## Fourier transform

`ipstudio.frequency.fft_engine`

The 2-D discrete Fourier transform of an $M \times N$ image,

$$F(u, v) = \sum_{y=0}^{M-1} \sum_{x=0}^{N-1} f(y, x)\, e^{-j 2\pi (u y / M + v x / N)},$$

is implemented three ways: from this definition, written as two matrix products $W_M f W_N$
thanks to the kernel's separability (cost $O(MN(M + N))$); as a radix-2 Cooley-Tukey FFT that
splits each 1-D transform into its even and odd samples recursively ($O(MN \log MN)$); and through
NumPy's FFT for production. The first two exist to be checked against the third (agreement to
$10^{-12}$) and to show the cost: doubling the side of a square image multiplies the naive
transform's time by about 8 and the FFT's by about 4.

**Reading a spectrum.** The log magnitude $\log(1 + |F|)$ is shown with DC at the centre. Distance
from the centre is fineness (the outer edge is the finest detail the grid holds), direction is
orientation (a line through the centre is perpendicular to a family of straight edges in the
image), and a real image's spectrum is point-symmetric, $F(-u, -v) = \overline{F(u, v)}$, so every
feature appears twice. Natural scenes fall off smoothly from the centre; an isolated bright spot
pair away from it is a periodic pattern.

**Windowing.** An image is not periodic, but the DFT treats it as if it were: the jump between
opposite borders spreads power along the axes. Spectra used for measurement are taken of the
image multiplied by a Hann window, $w(y, x) = \sin^2(\pi y / M) \sin^2(\pi x / N)$, which
removes the jump at the cost of widening every peak to about two bins.

## Frequency-domain filters

`ipstudio.frequency.frequency_filters`, `ipstudio.frequency.highboost`

Filtering is the convolution theorem, $g = \mathcal{F}^{-1}\{H \cdot F\}$, with real, radially
symmetric transfer functions (so $H(u, v) = H(-u, -v)$ and the output stays real). Low-pass with
cutoff $D_0$:

$$H_{\text{ideal}} = [D \le D_0], \qquad H_{\text{Gauss}} = e^{-D^2 / 2D_0^2}, \qquad H_{\text{Butterworth}} = \frac{1}{1 + (D/D_0)^{2n}}.$$

High-pass is $1 - H_{lp}$; band-reject and band-pass follow Gonzalez and Woods.

**Gaussian in both domains.** A spatial Gaussian of width $\sigma$ pixels has the transfer function
$e^{-2\pi^2 \sigma^2 D^2}$, which is $H_{\text{Gauss}}$ with

$$D_0 = \frac{1}{2\pi\sigma}.$$

Filtering in either domain gives the same image to about $2 \times 10^{-5}$ of the range; the
difference is the spatial kernel's truncation at a few $\sigma$.

**Reach.** Every transfer function is a spatial kernel $h = \mathcal{F}^{-1}\{H\}$. The sharper the
cutoff, the longer $h$ rings: a Gaussian decays fastest, a Butterworth rings more as its order
grows (order 1 reaches about 25 pixels at $D_0 = 0.05$, order 4 about 60), and the ideal filter's
kernel, a 2-D sinc, decays so slowly that it is not local at all, which is the ringing it is
known for. The reach (the half-width outside which a negligible share of $\sum |h|$ remains)
decides the padding against wrap-around and the halo of block processing.

**High-boost** adds the image's detail back on top of it:

$$H_{hb} = 1 + (A - 1)\, H_{hp} \quad \Longleftrightarrow \quad g = f + (A - 1)(f - f_{lp}).$$

$A = 1$ changes nothing, $A = 2$ is unsharp masking. Since $H_{hp}(0, 0) = 0$ the mean brightness
is kept (the textbook form $A f - f_{lp}$ also brightens by $A - 1$). Colour images are sharpened
on their luma only: $\mathrm{RGB} + (Y' - Y)$, which avoids colour fringes. High-frequency emphasis
generalises it to $k_1 + k_2 H_{hp}$.

## Periodic noise

`ipstudio.frequency.notch`, `ipstudio.frequency.interference`

**Detection.** A sinusoid of frequency $(u_0, v_0)$ puts a spike pair at $\pm(u_0, v_0)$. Every
local maximum of the windowed log spectrum is compared with its *local* background, like a
constant-false-alarm-rate (CFAR) radar detector: the cells of a $15 \times 15$ neighbourhood outside
its central $5 \times 5$ give a median and a robust spread (median absolute deviation). A peak
counts when it stands several robust deviations above that median *and* a margin above the 90th
percentile of the same cells, which rejects points on the ridges straight edges make (bright on
both sides). A ring-wide background would not work near DC, where a ring mixes the scene's
bright axes with dark background. Clipped noise adds harmonics and mixing products ($2A$,
$2A - B$); after the primary peaks, only those few predicted positions are tested, with a lower
threshold.

**Fitting instead of notching.** A notch filter removes all energy near the noise frequencies,
the scene's included, and depends on how the borders are padded. The studio fits the pattern
instead: for frequencies $(u_k, v_k)$,

$$\eta(y, x) = \sum_k a_k \cos 2\pi(u_k y + v_k x) + b_k \sin 2\pi(u_k y + v_k x),$$

with $a_k, b_k$ (and a constant, not subtracted) by least squares. The normal equations
$D^\top D\, c = D^\top g$ are a $(2K + 1)$-square system accumulated block by block, so the fit
streams over images of any size.

**Frequency refinement.** A sinusoid fitted at a slightly wrong frequency drifts out of phase
across the image. Each frequency is refined to the maximum of the windowed periodogram,

$$P(u, v) = \Big|\sum_{y, x} w(y, x)\, g(y, x)\, e^{-j 2\pi(u y + v x)}\Big|^2,$$

the maximum-likelihood estimate of a sinusoid's frequency in noise. It is evaluated on a small
grid around the estimate (separable exponentials make a whole grid two matrix products per
block), refined with parabolas, and the grid shrinks eightfold per iteration. For a whole scene,
the region's estimate is good to a fraction of the *region's* frequency step, $1/N_{\text{region}}$,
which is many steps of the scene; the search therefore spans $N_{\text{scene}} /
N_{\text{region}}$ scene steps with points half a step apart. On a 4096-pixel test scene with 2%
stripes found on a 512-pixel region, 33% of the pattern remained when the region's frequency was
used as it was, 1.4% after refinement.

**Optimum notch filtering** (Gonzalez and Woods) subtracts a locally weighted estimate,
$\hat f = g - w \eta$, with the weight that minimises the local variance of the result,

$$w = \frac{\overline{g\eta} - \bar g\,\bar\eta}{\overline{\eta^2} - \bar\eta^2},$$

bars being means over a neighbourhood. It matters where clipping cut the stripes off; elsewhere
$w \approx 1$. A clipped pixel only tells that $f + \eta$ reached the clip level, so $f \ge
\text{level} - \eta$: clipped pixels are restored from unclipped neighbours on the same side of
the range, never beyond that bound.

## Histograms and contrast

`ipstudio.spatial.histogram`, `ipstudio.spatial.clahe`

**Equalization** maps each value through the cumulative distribution, $s = \mathrm{CDF}(r)$, so
the output is close to uniform. The CDF is interpolated linearly inside each bin, so
floating-point data are mapped smoothly rather than quantised to the bin count.

**Matching** maps the source's distribution onto a reference's, $g(r) =
F_{\text{ref}}^{-1}(F_{\text{src}}(r))$. *Robust* matching clamps the probability to $[0.005,
0.995]$, which is the same as clipping both images to their 0.5 and 99.5 percentiles first:
specular roofs and saturated pixels cannot stretch the mapping.

**CLAHE** equalises each tile with its own mapping and blends the four nearest tiles' mappings
bilinearly. Each tile histogram is clipped at $\beta = \max(1, \lfloor c\, N_{\text{tile}} / L
\rfloor)$ and the excess redistributed, which bounds the mapping's slope, and so the contrast
gain, by about the clip limit $c$. The implementation matches OpenCV's within one grey level.
For satellite data the bins span the 0.5 to 99.5 percentiles: from minimum to maximum, a few
specular pixels would squeeze the bulk of the image into a few bins.

All three are display operations, except matching used to bring one band onto another's scale
before a modelled step.

## Convolution and correlation

`ipstudio.spatial.convolution`, `ipstudio.spatial.filters`

Correlation $\sum h(i, j) f(y + i, x + j)$ and convolution (the kernel flipped) are implemented
directly, separably and by FFT. The difference matters for asymmetric kernels: a Sobel kernel
used in correlation gives the derivative with the opposite sign. A kernel is separable when its
matrix has rank 1 (one nonzero singular value), $h = c\, r^\top$; two 1-D passes then cost $2k$
instead of $k^2$ per pixel. The FFT costs the same whatever the kernel's size, and a benchmark
sets where it starts to win. Median filtering removes impulse noise that any linear filter only
spreads; the bilateral filter weights neighbours by both distance and similarity, so it smooths
without crossing edges.

## Restoration

`ipstudio.restoration`

**Degradation model.** $g = h * f + n$, or $G = H F + N$. A sensor's blur is described by its MTF
at Nyquist; a Gaussian PSF of width $\sigma$ has MTF $e^{-2\pi^2\sigma^2 f^2}$, so a gain $G$ at
the Nyquist frequency of a grid $r$ times coarser, $f = 1/2r$, means

$$\sigma = r\, \frac{\sqrt{-2 \ln G}}{\pi}.$$

**Inverse filtering**, $\hat F = G / H$, divides the noise by $H$ too: wherever $H$ is near zero
(the zeros of motion and defocus blurs, the high frequencies of any blur) the noise explodes.
Thresholding or radially limiting the division helps, but needs tuning.

**Wiener filtering** minimises the mean squared error:

$$W = \frac{\overline{H}}{|H|^2 + P_n / P_f}.$$

Where the signal dominates, $W \approx 1/H$; where the noise does, $W \to 0$. The studio needs no
tuning because both spectra are estimated from the degraded image:

* the **noise**: where $|H| < 0.01$, $G$ is practically pure noise, and white noise has the same
  power at every frequency, so the mean windowed power there gives $\sigma^2$ (within 1 to 3% on
  all four sensors' tiles);
* the **scene**: natural scenes have power spectra close to a power law, $P_f(D) = A D^{-\beta}$
  with $\beta$ near 2. Where the blur keeps most of the signal, $P_f = (P_g - \sigma^2) / |H|^2$
  is reliable, and a straight line in log-log coordinates extends it to all frequencies.

Spectra are per pixel (power divided by the number of pixels), so they do not depend on the size
of the grid the filter runs on; a whole scene is deblurred block by block with the noise level
and spectrum fixed beforehand.

**Constrained least squares** chooses, among all estimates whose residual matches the noise,
$\|g - h * \hat f\|^2 = \|n\|^2$, the smoothest by the energy of its Laplacian $p$:

$$\hat F = \frac{\overline{H}}{|H|^2 + \gamma |P|^2}\, G,$$

with $\gamma$ found by bisection. It needs only the noise level.

**Borders.** A restoration filter's kernel reaches much further than the blur, so the image is
padded by mirroring, by $\max(32, 4 \times \text{reach of the blur})$ pixels; for a blur that is
not mirror-symmetric (motion), the periodic-plus-smooth decomposition removes the border jump
instead.

**Measuring an MTF.** From a slanted edge (the edge spread function, differentiated and
transformed), or against a sharper image of the same ground: the coarse sensor's bands are mixed
to resemble the sharp PAN spectrally, and the mixture is fitted as the sharp PAN blurred by a
Gaussian and shifted. Landsat 8's PAN measured 0.26 at Nyquist this way against SPOT 6.

## Features

`ipstudio.features`

**Canny.** Gaussian smoothing, gradient magnitude and direction, non-maximum suppression along
the gradient, then hysteresis between two thresholds (here quantiles of the gradient magnitude,
so they adapt to each image). For several bands, **Di Zenzo's** gradient takes the direction of
largest change of the multi-band image: the largest eigenvalue of the structure tensor
$\sum_k \nabla f_k \nabla f_k^\top$.

**Harris and Shi-Tomasi.** The structure tensor $M$, smoothed over a window, has two large
eigenvalues at a corner. Harris scores $\det M - k\,(\mathrm{tr}\, M)^2$; Shi-Tomasi the smaller
eigenvalue. Corners are kept at least a few pixels apart and ranked by strength alone.

**HOG.** Gradient orientations are histogrammed in 8-pixel cells (9 bins, magnitude-weighted,
each vote shared between the two nearest bins), and cells are normalised in overlapping $3 \times 3$ blocks, so the
descriptor describes local shape independently of contrast.

**SIFT** (OpenCV): keypoints are extrema of a difference-of-Gaussians scale space, described by
gradient histograms around them, and matched by nearest neighbour with the ratio test (0.8) and
a mutual check. **RANSAC** then fits a transformation to random minimal samples of matches and
keeps the one most matches agree with, which tolerates many wrong matches.

## Registration and alignment

`ipstudio.frequency.phase_correlation`, `ipstudio.features.registration`, `ipstudio.features.alignment`

**Phase correlation.** A translation by $s$ multiplies the spectrum by a phase ramp,
$f(x - s) \leftrightarrow F(u)\, e^{-j 2\pi u \cdot s}$. The normalised cross-power spectrum keeps
only the ramp,

$$R = \frac{F_m \overline{F_r}}{|F_m \overline{F_r}|} = e^{-j 2\pi (u s_y + v s_x)},$$

whose inverse transform is an impulse at $s$; a parabola through the peak gives the sub-pixel
part. Normalising away the magnitudes makes it insensitive to brightness and contrast, which is
why it works between a PAN and an MS band. The Hann window both images share biases the peak
towards whole pixels (up to 0.15 pixels); shifting one image by the estimate with a Fourier
shift and measuring again removes the bias.

**Band alignment.** Bands look different (vegetation reverses contrast between red and near
infrared), so a band $m$ is compared with a prediction of itself, $p$: the weighted sum of the PAN
(on the MS grid) and all other bands closest to it. If $m$ is displaced by $d$, then to first
order

$$p(x) \approx b + a\, m(x + d) \approx b + a\, m(x) + a\, d \cdot \nabla m(x),$$

a linear regression of $p$ on $m$ and its two derivatives whose coefficients give $d$. Iterating
on the band shifted back by the current estimate converges; the median over tiles is the shift,
and the tiles' scatter its uncertainty. The correction resamples once with a windowed sinc, which
keeps detail up to almost the finest period.

## Image fusion

`ipstudio.fusion.pca`, `ipstudio.fusion.atrous`, `ipstudio.fusion.wavelet_fusion`

**PCA.** With pixel vectors $x$, means $m$ and covariance $C$: $C v_i = \lambda_i v_i$, components
$y_i = v_i^\top (x - m)$, exact inverse $x = m + \sum_i y_i v_i$. The eigenvectors come from the
studio's own **Jacobi** solver: each rotation zeroes one off-diagonal covariance; later rotations
disturb earlier zeros, but the off-diagonal sum of squares falls with every rotation,
quadratically near the end. It stops when the largest covariance is negligible *relative to* the
matrix (satellite covariances of $10^5$ never fall below an absolute $10^{-15}$).

**The a trous transform.** Each level smooths with the cubic B-spline kernel $[1, 4, 6, 4, 1]/16$,
separably, with $2^j - 1$ zeros between the taps at level $j$:

$$c_0 = f, \qquad c_{j+1} = h_j * c_j, \qquad w_{j+1} = c_j - c_{j+1}, \qquad f = c_J + \sum_{j=1}^{J} w_j.$$

No plane is subsampled, so the transform is shift-invariant and the reconstruction is a sum.
The finest plane $w_1$ holds little but noise in a blurred image; its robust spread is the classic
noise estimate.

**Fusion rules.** Approximations are averaged; for each detail coefficient, the input with the
larger coefficient (*largest*) or the larger local energy over a small window (*energy*) is kept.
The decimated DWT does the same on its subbands but is not shift-invariant: its result changes
when the inputs move by one pixel.

## Pan-sharpening

`ipstudio.fusion.pansharpening`, `ipstudio.fusion.resolution`, `ipstudio.fusion.scenes`

**Geometry.** A pair has a resolution ratio $r$ and a grid offset: MS pixel $i$ is centred at PAN
position $r i + (r - 1)/2 + \text{offset}$. Every upsampling and degradation honours the offset;
leaving it out shifts colours against detail by half a PAN pixel on Landsat 8 and Pleiades Neo.

**The blur between PAN and MS.** The MS image is modelled as the PAN-resolution scene seen through
a Gaussian of width $\sigma$ PAN pixels and sampled on the MS grid. For the right $\sigma$, the
blurred and sampled PAN is best explained as a weighted sum of the MS bands, so $\sigma$ is found
by a golden-section search on the $R^2$ of that regression.

**One formula.** Every method adds PAN detail to the interpolated bands:

$$\widehat M_k = \widetilde M_k + g_k\, (P - P_L).$$

* *Component substitution* takes $P_L$ from the MS image: an intensity $I = \sum_k w_k
  \widetilde M_k$ that the PAN replaces. **PCA** uses the first principal component; **adaptive
  Gram-Schmidt** the weights that best explain the degraded PAN, with $g_k = \mathrm{cov}(M_k,
  I)/\mathrm{var}(I)$.
* *Multiresolution analysis* smooths the PAN: the **a trous** transform over $\log_2 r$ levels,
  the **DWT**, or a **Gaussian matched to the measured blur** (*MTF filter*), applied through the
  same sampling and interpolation as the MS bands so that $P_L$ has been through everything they
  have.

**Gains.** *Additive*: $g_k = \mathrm{std}(M_k)/\mathrm{std}(P_L)$, the same visible detail in
every band. *Regression*: $g_k = \mathrm{cov}(M_k, P_L)/\mathrm{var}(P_L)$, little detail where a
band does not follow the PAN. *Proportional*: $g_k = \widetilde M_k / P_L$, so
$\widehat M_k = \widetilde M_k\, P / P_L$ and each pixel's spectrum keeps its direction (this needs
a true zero, one more reason for reflectance).

Band statistics are computed first and held fixed, so a scene processed in blocks gets the same
result as one processed whole.

## Scoring pan-sharpening

`ipstudio.evaluation.pansharpening_metrics`, `ipstudio.evaluation.wald`

With a reference $R$ and a result $F$ (bands $k = 1 \dots K$, ratio $r$):

* **ERGAS** (Wald, 2000), the relative error of all bands, lower is better:
  $$\mathrm{ERGAS} = \frac{100}{r} \sqrt{\frac{1}{K} \sum_k \left(\frac{\mathrm{RMSE}_k}{\mu_k}\right)^2}.$$
* **SAM**, the mean angle between the spectra of corresponding pixels, in degrees. It sees colour
  errors and ignores brightness errors.
* **Q** (Wang and Bovik), in windows overlapping by half:
  $$Q = \frac{4\, \sigma_{xy}\, \mu_x \mu_y}{(\sigma_x^2 + \sigma_y^2)(\mu_x^2 + \mu_y^2)},$$
  correlation, brightness and contrast in one number (SSIM without its constants).
* **sCC**, the correlation of the two images' Laplacians: is the detail right?

**Wald's protocol** makes a reference: both images are degraded by $r$ with the pair's own
measured blur, the degraded pair is sharpened, and the result is compared with the delivered MS
image. The degraded PAN is then exactly as sharp as the original MS image, so a perfect method
would return the reference.

**Without a reference** (Alparone et al., 2008), at full resolution:

* $D_\lambda$, the mean change of $Q$ between every two bands, from the MS image to the result;
* $D_s$, the mean change of $Q$ between each band and the PAN (on the MS grid, the degraded PAN
  against the MS bands; at full resolution, the PAN against the result);
* $\mathrm{QNR} = (1 - D_\lambda)(1 - D_s)$, 1 at best;
* *detail*: the correlation of the result's fine detail with the PAN's;
* *consistency*: the ERGAS of the result degraded back to the MS grid against the MS image (Wald's
  first property).

All of these depend on where zero is: digital numbers with an offset (about 5000 in Landsat)
hide errors, which is why everything is scored in reflectance.

## Block processing

`ipstudio.core.blocks`, `ipstudio.core.planning`, `ipstudio.core.execution`

An image is split into core blocks, each read with a **halo** of $h$ pixels on every side. If $h$
is at least the operation's reach (how far an output pixel depends on its neighbours), every
output pixel sees the neighbourhood a whole-image run would give it, and the core of each block is
exact. At the image border the halo is clipped, not padded, so the operation pads the edge
itself exactly as it would for the whole image. Operations must therefore be local and handle
edges the same way whatever their input size; the tests compare blocked and whole-image results
for every filter and sharpening method.

Global quantities (histograms, band statistics, the blur, a stripe pattern) are computed first,
in a streaming pass or on a sample, then held fixed while blocks are processed. The planner takes
each operation's memory per pixel and the policy's budget, and picks the largest blocks that fit,
or the whole image when it does.

Two whole-scene corrections show the limits of locality. Subtracting a fitted stripe pattern
needs no halo at all: the pattern is a known function of position. A Wiener filter's kernel is
not compact, so each block reads a margin of $\max(32, 4 \times \text{reach of the blur})$ pixels;
blocks then agree with the whole image to below one stored level ($10^{-4}$ in reflectance).
