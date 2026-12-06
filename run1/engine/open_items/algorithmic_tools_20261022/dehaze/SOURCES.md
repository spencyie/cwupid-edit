# Dehaze: primary evidence and implementation provenance

[Adobe's own tutorial](https://www.adobe.com/learn/lightroom-cc/web/bring-dull-colors-to-life)
describes Dehaze as a physical light-transmission model, with positive removal
and negative atmospheric addition. It does not publish the actual rendering
implementation, color transforms, spatial priors or slider mapping.

The Adobe-assigned [US20160239945A1](https://patents.google.com/patent/US20160239945A1/en)
discloses constrained transmission estimation and content-visibility protection.
It is relevant mathematical evidence, not proof that the shipped product uses
every disclosed operation. Adobe researchers' [Tang/Yang/Wang CVPR2014 paper](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Tang_Investigating_Haze-relevant_Features_2014_CVPR_paper.html)
studies complementary haze cues and the limits of simple priors. Our lightweight
runtime uses neither their learned estimator nor their code. No claim about
patent clearance or exact product lineage follows from this investigation.

The independently written scattering/dark-channel equations follow
[He/Sun/Tang's CVPR2009 author project](https://people.csail.mit.edu/kaiming/cvpr09/index.html),
with edge-aware transmission refinement from their
[Guided Image Filtering author project](https://people.csail.mit.edu/kaiming/eccv10/index.html).
Only the papers/mathematics were used; no author executable source was copied.

The exploratory `haze_lines` and `hybrid` trials use a simplified interpretation
of [Berman/Treibitz/Avidan CVPR2016](https://berman-dana.github.io/NonLocalDehazing/index.html),
omitting the paper's airlight estimator and sparse regularizer. They were weak
in these trials and are not the deployable action. The original author's
repository `danaberman/non-local-dehazing` has a noncommercial/share-alike license
(`LICENSE.md`, Git blob `ffa25f18e30e3e68dfba5d06225d17a679a0ab60`). That file was
inspected; its implementation was not copied or used as a runtime dependency.

Targeted public Adobe GitHub searches (`org:adobe Dehaze`, `org:adobe dehazing`,
and AdobeDocs/lightroom-api-docs) found API types/schema fields and XMP examples,
not verified current pixel-rendering code. For example, [aio-lib-photoshop-api
types](https://github.com/adobe/aio-lib-photoshop-api/blob/6aba4f232774beecb4c4d6c852a5dd0de8193271/src/types.js)
expose a parameter, not the algorithm. A negative search is not proof that no
public implementation exists. Unattributed secondary claims about exact vendor
radii/bands/constants were not treated as implementation evidence.

`dehaze.py` is the deployable **neutral** atmospheric operator. Its linear-sRGB
airlight is fixed at white. This avoids the cyan/magenta errors visually observed
in automatic colored-airlight trials, but cannot fully undo arbitrarily colored
scattering. The response, spatial fractions, scene-confidence function and
content lower bound are our own engineering choices. They are not native
Lightroom settings and do not automatically validate existing action labels.

Only NumPy and OpenCV are needed by the deployable action. SciPy is used solely
by the optional, rejected haze-line trial. No trained weights, network call,
inpainting, Heal/remove or synthesized content is involved in the action path.
