# STB confidence, model support and association controls

The STB implementation now exposes independent controls for image scoring, model support, OTF fitting and short-track association.

## Implementation

- Tracer shaking confidence uses an unclipped square-root measured/model intensity ratio by default. Invalid or nonpositive accumulated scores are rejected. Extreme scores above 30 times the initial mean are excluded when recomputing the relative rejection reference. The confidence is an intensity score rather than a probability.
- Model subtraction, addback and candidate evaluation share consistent rounded, image-clipped bounds. Their support can be enlarged independently of the confidence scoring core. The augmented region expands to contain this support.
- Short-track candidate association has a dedicated radius independent of the neighbour-field radius used for estimating motion. Optional last-position fallback performs a second association attempt.
- OTF fitting has an independent image-window radius. The existing estimator is retained.
- Python bindings expose the added native fields. GUI controls generate the corresponding named options.

## Configuration and GUI

Append optional named settings after the existing positional object configuration fields.

| Configuration key | Default | GUI location | Meaning |
| --- | --- | --- | --- |
| convergence_link_radius_vox | Automatic | STB | Positive association radius in voxels. Automatic omits this option and uses the native species-dependent default. |
| convergence_link_fallback | false | STB | Retry short-track association around the last position. |
| tracer_model_support_ratio | 1 | Tracer Object | Model-support radius divided by scoring radius, at least 1. |
| otf_fit_radius_px | 0 | Tracer Object | OTF fitting radius in pixels. Zero uses the particle radius. |
| tracer_raw_confidence | true | Tracer Object | Enable unclipped intensity-ratio confidence. |

For a particle radius of 2 pixels and support ratio 2, nominal interior scoring and model-support regions are 4 by 4 and 8 by 8 pixels. Subpixel rounding and image boundaries affect actual extents.

Existing positional files remain readable. Default confidence and association behaviour changes with this implementation. Ghost thresholds should be reassessed because the confidence distribution changes. Setting tracer_raw_confidence=false restores clipped confidence scoring. A support ratio of 1 retains equal scoring/model radii. Consistent model bounds remain active independently of that ratio.

The tracer-specific controls apply to objects configured as Tracer. Native Bubble scoring retains its existing treatment. The GUI follows the existing configuration-generation workflow. General configuration loading is an existing unimplemented feature in this clone.

Affected backend files are inc/libSTB/Config.h, src/srcSTB/Config.cpp, src/pybind_OpenLPT/pyConfig.cpp, src/srcSTB/STB.cpp, src/srcSTB/OTF.cpp and src/srcSTB/Shake.cpp. GUI changes are in gui/views/tracking_settings_view.py.

