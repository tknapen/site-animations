# Sources

The multiplicative attention field model, as used in the lab's papers on attention and pRFs:

- van Es DM, Theeuwes J, Knapen T (2018). Spatial sampling in human visual cortex is modulated by both
  spatial and feature-based attention. eLife 7, e36928. doi:10.7554/eLife.36928
- Sheikh Abdirashid S, Knapen T, Dumoulin SO (2025). The precision of attention controls attraction of
  population receptive fields. Journal of Vision 25(11), 3. doi:10.1167/jov.25.11.3
- Sheikh Abdirashid S, Knapen T, Dumoulin SO (2025). Attraction of population receptive fields towards the
  attended locus is invariant to contrast. bioRxiv. doi:10.1101/2025.07.01.662547

What the clip computes. For a pRF N(mu_p, sigma_p) and an attention field N(0, sigma_a) centred on fixation,
the product is a Gaussian with centre mu_p * sigma_a^2 / (sigma_a^2 + sigma_p^2) and variance
sigma_p^2 * sigma_a^2 / (sigma_p^2 + sigma_a^2). The clip shows this plain product. The Journal of Vision
paper fitted a Gaussian attention field with an offset; the offset is not shown.

The site's owner confirmed on 2 December 2026 that the model that fits the data best is slightly more complex
than the plain product shown, and asked for the page to say so and link to the paper.
