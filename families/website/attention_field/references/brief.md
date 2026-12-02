# Brief: an attention field pulls a pRF (website clip)

For the Knapen Lab website: the page on computational models, under a new heading "Attention fields" in
Approach. Proposed in the website review of 1 December 2026 and approved by the site's owner.

The page says that attending a location pulls pRFs toward it, and that attention field models describe this
as a multiplication: the pRF is multiplied by a Gaussian attention field centred on the attended location,
and the product lies closer to that location. Show it.

Left: the visual field with the attention field at fixation and a pRF, drawn where it lies without attention
(dashed) and with attention (solid). Right: the profiles along the horizontal meridian, with the shift of
the centre marked. The attention field starts wide and narrows, and the shift grows. Then five more pRFs at
other positions appear, the field widens and narrows again, and all of them move toward fixation together.

The viewer should take away that a multiplication is enough to move receptive fields, and that the
precision of attention sets how far.

The numbers are the closed form for a product of two Gaussians, with illustrative parameters
(data/parameters.json). The clip is labelled as a simulation. Silent, 15 seconds, 2:1, light and dark
renders.
