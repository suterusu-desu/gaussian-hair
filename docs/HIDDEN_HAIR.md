# From measured surface to seated hair

Photographs only show the outside of a hairstyle. This page explains how the library
decides what happens underneath, so that hair fills the volume, grows from the scalp
and parts where it should. It covers the reasoning behind the default stages, some
alternatives that stay switched off, and a set of small CPU experiments that test the
ideas one at a time.

The measured surface is a boundary condition. Even perfect outer tangent planes do
not determine hidden hair density. Moving fibers behind an opaque shell changes
no measured ray. This is why fitting a fixed set of spline offsets to visible
matte, grayscale and doubled angles can leave a daylight channel behind the
neck. A missing path has no offset gradient. Dense roots beside an excluded
strip do not put any follicles inside it either.

Conventions for the CPU experiments are mm, +Y down, +Z posterior, scalp width
W, most inferior eligible y coordinate B. Use the actual collision body,
including the shoulders. Body, masks, camera evidence and part are immutable.

## Default reconstruction and research controls

The default measured path now uses image-plane fusion with weak-patch recovery,
same-bank leave-one-out interpolation, constrained elastic fairing, multimodal
sheet combing, guide supply and discrete transfer after seating. Opposite
crossings swap as pairs. An area deficit can pull a surplus follicle into a
part slot. UV and tile attributes are recomputed after attachment changes.
The final arch proposal and the post-drape rear field pass both require
physical clearance. Two projections of the part integrate strand diameter
times projected length per unit area. The oblique projection catches gaps
along a sloping frontal bank that the vertical one misses. Underfilled
areas can borrow a root from a saturated bank on the same side, retaining
the donor's distal stations. A sparse subset of outer fibers can lift along
observed normals. After draping, a capacity-limited adjustment redistributes
inner paths across sparse transverse depth intervals behind the neck.
Full-density XPBD, macro-guide dynamics, alternative direction estimators
and benchmark-only perturbations stay opt-in.

Inspect flow.json for measured versus packed axes, fit.json for guide losses,
production/arches.json for transfer and reattachment, and body.json for
post-drape depth redistribution. Final fiber agreement must be evaluated
separately. Evaluate the free and dressed archives against the same cameras
and keep all fitting rows disjoint from evaluation.

### Gaussian input quality

The bundled gaussians.fit_field is a compact fixed-count bootstrap for a
hair matte. Its bounded Cholesky factor, fixed resolution and RGB-only shading
limit fine detail. It does not train a view-dependent full head. Prefer a
calibrated upstream field when available. Supply positions and covariance in
mm and mm², opacity, optional diffuse RGB and explicit training indices.
Separate the host from hair before importing a full-head fit.

For a larger upstream fit, accumulate projected position-gradient magnitudes
by visible sample. Split broad high-error ellipsoids along their long axis
and clone compact high-error ones under a hard population budget. Preserve
transmission at coincident clones with child opacity 1 − √(1 − a), prune
weak samples and carry optimizer moments only for unchanged rows. These
operations, a multiscale reconstruction loss and a pixel-footprint schedule
are candidates for a future scalable backend in gaussians.py. A direction
penalty on every Gaussian would also reshape non-hair features. Restrict
such penalties to verified hair samples and evaluate on separate views.

## 1. Transport before smoothing

Intersect each strand once at its first downward crossing of h=B+1.1W. This
counts paths, avoiding double counting waves. Also report area mass using r².
For each of four quadrants about the scalp center, estimate a target weight

    b'_j = Σ_{samples in j, |y-h| ≤ 0.08W} |t_y| / occupancy(voxel(x,0.04W)).

This is a projected shell support prior, not a measurement of interior mass.
Round N b'/Σb' and N times eligible area fractions of farthest-site Voronoi
cells to integers b and a by largest remainders. Abstain on absent stock or
support. Generate a finite bank of nearby front paths with a new barycentric
seat and a clamped join to a measured path. Reject unsafe proposals first.

    min_X  <C,X> + ||X1-a||₁ + 2 ||Xᵀ1-b||₁
    L ≤ X ≤ U,   ΣX=N,   X1 ≤ max(old row count, floor(1.5a)).

C is 1/4 on front routes and zero elsewhere. Keep existing front stock, at
least 60% per rear cell and a representative of each parent. U is actual
stock plus verified proposals. This is min-cost flow. Route N units through
source cells, then destinations, then sink. Split each marginal arc at its
quota with costs -w then +w (w=1,2 respectively). The cost equals the stated
absolute penalty up to a constant. Integer bounds and network incidence give
an integral optimum. Check the computed solution. Within each arc take the
best measured support. A hard quota requires zero slack feasibility, e.g. a
cut with capacity below demand makes it impossible. Report misses. The soft
problem always admits unchanged stock under these bounds. No count guarantee
implies uniform radius mass or view coverage.

For each rear fan, move a minority of weakly supported paths in monotone order
onto depth ranks (i+1/2)/k. On a radial interval [skin+0.025W, shell], the
harmonic coordinate φ''=0 with endpoints 0,1 is normalized distance. Equal
ranks minimize squared 1-D transport by the exchange inequality
2(x₂-x₁)(y₂-y₁)≥0. The largest unoccupied interval in that ideal column is
at most its length/k. A real ray can miss, and fairing, rejection and a
different diagnostic section break this bound. Measure the actual gaps.
Smooth displacement, not position, with (I+2.2⁴D₂ᵀD₂)⁻¹. Clamp both joins,
resample, and recheck entire changed paths.

To recover a vector extension, remove cross-part neighbor edges. Try 100
perturbed Prim forests on 1-|tᵢ·tⱼ|, propagate relative signs on tree edges,
maximize Σ_edges tᵢ·tⱼ over trials and orient each component by its signed
anchor sum. Orthogonal or unanchored components remain ambiguous. Solve on
the active 6-neighbor grid

    Δf = 0, f|shell = signed t, f|scalp = unit(n+d min(1+n·d,1)),
    ∂ν f|neck or cut = 0.

Omitted faces contribute no flux. Require an anchor in every component.
The energy Σ_edges ||fᵢ-fⱼ||² has positive definite free block since a
zero-energy difference is constant per component and zero at its anchor.
Normalize only after solving. A cancellation gives no direction. Use the
field as a soft directional prior on hidden paths. Keep the scalar depth
prior separate. Harmonic extension does not conserve flux. Restrict inferred
root eligibility to the anatomical mask even where visibility is low.

For S shell samples, E neighbor edges, V voxels, P stations, R candidate
routes and F scalp sites, expected indexing cost is O(S log S + FP) or
better with cached sites. Sign search costs O(100 E log E), grid CG O(V)
per iteration, banded fairing O(P). Transport has O(4F) arcs plus slack,
e.g. O(N E_flow log F) with unit augmenting paths. The implementation uses
a sparse LP. Path ranking costs O(R log R) plus neighbor and clearance queries.

## 2. Dimensional part

A normal component of 0.5 relative to a unit tangent already launches at
26.6°. A single lifted sample followed by a return to the scalp has essentially
no sustained clearance. Measure lift against the actual surface at multiple
arc distances. Distinguish coverage, launch angle and height.

Select missing slots by eligible triangle area near the seam with alternating
longitudinal phases and a density-scaled exclusion radius. Donate only from
surplus cells. Solve rectangular minimum-cost seat matching with explicit
unmatched columns. Retain the old distal shaft. Then pack longitudinal
micro-lock centers at separation 0.025W, place the other bank at gap
midpoints and let w=(1-(distance/0.025W)²)₊². Use θ=24°+11°w and the
first station beyond L=(0.24+0.065w)W. Resolve the projected measured
axis toward the distal chord. With unit tangent t and outward normal n,

    r(0)=root, r'(0)=cos θ t + sin θ n, r(L)=exit, r'(L)=distal tangent.
    min ∫₀ᴸ ||r''||² ds  ⇒  r''''=0.

Here L is snapped to the actual join and s is reference arc length. This
is linearized bending, not an inextensible nonlinear rod. The cubic Hermite
solution is unique since the second variation is positive on nonzero
clamped perturbations. For a curvature-matched join use the analogous
minimum-jerk quintic, r⁽⁶⁾=0 with prescribed endpoint accelerations.
Continuity is analytic at the join. Samples still need turn, side, seat and
radius tests. Roll back rejected proposals. Use radial whorl directions
only if no reliable part exists. No cap can substitute for missing seats.

Packing with ordered queries costs O(m log m) plus search, rectangular
assignment O(m²n) for m≤n with O(mn) storage. Arch evaluation is linear
in changed stations plus spatial queries.

## 3. Visibility and coherent topology (design for the image optimizer)

For each depth-sorted footprint with optical thickness τ and feature
v=(1, gray, cos 2θ, sin 2θ), composite over the conditional suffix B.
With preceding transmission T, an insertion changes the premultiplied
pixel by exactly

    ΔY = T (1-exp(-τ)) (v-B).

For removal negate this term with the old prefix and suffix excluding the
removed event. For multiple overlapping changes replay the affected sorted
span once, retaining the old prefix and conditional tail. Adding isolated
deltas would double count mutual occlusion. For target coverage a*, missing
optical depth is [log((1-a)/(1-a*))]₊ for a*<1. Clip only for numerical
reporting at saturation. Rank split, birth and deletion by the finite gain

    Σ_views,pixels [ℓ(Y)-ℓ(Y+ΔY)] - λ Δ(number of paths)
    ℓ = wₐ |a-a*| + wᵧ |gray-gray*| + wₒ c* ||o-a o*||₁.

o is the premultiplied doubled-angle pair and c* is directional confidence.
Use identical masks, body depth and loss normalization on both sides. Recompute
the true tapered footprint for each child. Two coincident half-depth replicas
give exactly zero gain before complexity cost. Splitting knots or halving
radii does not in general halve optical thickness. Accept only improving,
seated edits with disjoint validation views reserved. An opaque prefix makes
ΔY zero, so hidden density must come from section evidence or a prior.
Cache prefix and suffix in O(H) for H hits after sorting. Score a single
event in O(1) per hit and a batch in O(changed span hits) after merging.

Transport orthonormal section axes by the shortest rotation between adjacent
tangents. For a=tᵢ×tᵢ₊₁ the rotation is I+[a]×+[a]×²/(1+tᵢ·tᵢ₊₁).
Reject antipodal kinks. Project the tangent rotation vector onto the transported
basis to obtain two curvature channels κ. Low-pass along arc length at dyadic
scales Sⱼ, S₀=I. Reconstruct by

    κ = S_J κ + Σ_{j<J} (S_j-S_{j+1}) κ.

Fit coarse bands to silhouettes and share signed detail bands within a lock.
A constant section offset b has derivative (1-κ·b)t in Bishop coordinates,
so tangents remain parallel for ||κ|| ||b||<1. Varying b adds b' and hence
angular deviation ≤ atan(||b'||/(1-||κ|| ||b||)). Limit derivatives before
splitting. Cost O(JP) with linear passes. This derivation is not evidence
of a rendered improvement.

## 4. Frozen body and offline drape

Keep all body coordinates fixed. For reliable outward rays with first shell
hit distance h, choose depth δ=clip(δ₀,r+ε,h-r-ε). Reject empty intervals
and missing rays. This is the unique Euclidean projection onto the feasible
interval. Never inflate an occluded skull to fill hair volume. A ray bound
alone cannot protect an oblique segment against a shoulder.

Predict with residual gravity (1-γ)g and a rest tether. For each length
constraint C=||xᵢ-xⱼ||-l, inverse masses w (zero at anchors), compliance
α and step h_t, accumulate multipliers within the step:

    Δλ = (-C-α λ/h_t²)/(wᵢ+wⱼ+α/h_t²)
    Δxₖ = wₖ ∇ₖ C Δλ.

Use hop 1 for stretch, hops 2 and 3 only across rest bends, reciprocal
neighbors for unilateral separation ceilings. Transport child rest edges
in guide frames and normalize to exact rest length. A projection, smoothing,
or length restoration can undo previous clearance. Recheck the complete
candidate against the body including excluded first segments, backtrack or
keep the safe input. This certifies accepted discrete paths under the probe,
not continuous motion, global equilibrium or fiber self-avoidance.
For I sweeps and bounded neighbor degree cost is O(IP), plus BVH construction
and queries (typically O(P log triangles) per pass, worst linear per query).

## Evidence and provenance

Use the same hashed inputs and seed for cumulative stages. Report misses
beside angle errors, unchanged controls beside edits, and attachment and
physical failures separately. A groom compared with its own input measures
retention, never reconstruction accuracy. No visibility image, directional
benchmark or energy proves visual parity. See experiments/evaluate.py for
the isolated transport and emergence study.

Independent implementations based on mathematical descriptions in HairGS,
Spaghetti Splatting §§6–7, Dr.Hair, Gaussian Haircut, HAAR, EfficientMonoHair,
Wispy to Voluminous, SAFE-Hair and the AnyHair method audit. No upstream source,
model parameters, meshes or photographic data are included.


## Reproduce the CPU studies

Use an environment with the fit dependencies and a C++17 compiler. Invoke
from the root of your checkout, with an immutable input directory and separate new
output directories. The bench runs on CPU. No photo or model download occurs.

~~~sh
python -m experiments.evaluate INPUT pilot --seed 7 --save
python -m experiments.benchmark INPUT p0 p0
python -m experiments.benchmark INPUT p1 p1
python -m experiments.population INPUT p0 p1 population.json
python -m experiments.benchmark INPUT scale scale
python -m experiments.drift_control INPUT drift.json
python -m pytest -q -p no:cacheprovider
~~~

Supply the following local files. Keep all archives, results and caches outside
the repository.

| Input | Contract |
| --- | --- |
| body.glb | Registered triangle body in metres. The input loader scales to mm. |
| head-masks.npz | Boolean scalp_faces and exclude_faces on the head triangle prefix |
| eligibility.npz | eligible triangle indices, a subset of permitted scalp |
| part.json | Ordered [z,x] pairs with increasing z |
| flow.npz | x and direction as S×3, confidence as S per measured sample |
| groom.npz | Registered strand archive with points, radii, host, bary and parent |
| short.npz and short-body.npz | Short control strand archive and its matched vertices in mm and triangles |

The pilot isolates exchange, depth, rebind and cubic arch. P0 compares input
with the cumulative exchange and harmonic depth proposal. P1 adds staggered
seats, opposite-route assignment, quintic arches and a 512-fiber guide
experiment. Scale repeats P1 from the original inputs with every strand in
the guide experiment. Population recomputes whole-groom QA for the two
earlier runs, replaying the same seeded short subset. The short control has
no long-hair section or measured part. It exercises the no-transfer case and
the independent guide experiment. Results contain hashes, diagnostics and
position-only long geometry. The short control is measured in memory.

Use the following distinctions when interpreting the numbers.

* At the chest, report count share and area share separately. The latter uses
  r². Scalp CV uses the area-weighted distribution of path supply per patch.
  This is a source-marginal diagnostic. The estimate of demand uses shell
  observations from the same asset and is not an independent target.
* The rear coverage test uses eight columns at each of B+(0.28,0.43,0.58)W.
  Split each measured skin-to-shell section into ten bins. Count a bin only
  when at least five paths cross it. The longest empty run includes both ends.
* The part test uses roots within 0.06W of the seam and paths longer than
  0.18W. Cast along the negative follicle normal at four distances and count
  early bank changes out to 0.16W. Pair swaps are atomic. Discard both
  proposals if one violates the corridor or host tests.
* Direction uses measured 3D axes, not image gradients. Query the eight
  closest segment midpoints, select by clamped point-to-edge distance and
  measure acos(|t·a|). Report confidence-weighted coverage within 0.04W,
  angle on that set, paired baseline change and a sensitivity assigning 90°
  to misses. The midpoint shortlist is an approximation.
* The reference-retention cohort uses the same 512 row IDs before and after,
  at 2 mm and 20°. It compares point sets without requiring row correspondence.
  A successful transfer can reduce retention by design. With independent
  truth, use eval_strands.evaluate at the desired distance and angle. For
  each source sample i, form the set Jᵢ of unique matching strand IDs. The
  point score is mean(1[Jᵢ nonempty]). SC is the macro average over reference
  strands s of maxⱼ Σ_{i in s} 1[j in Jᵢ] / |s|. Reverse SC interchanges
  the populations. Exclude tips from both denominators. The cost is typically
  O(P log Q + H log H) for P queries, Q targets and H returned hits.
* groom_qa.usability accepts known per-strand breach flags and root distances.
  body_usability runs native seated, swept, centerline and nearest-surface
  tests. Distinguish distance to a triangle from barycentric reconstruction
  error. Disorder uses four neighbors at equal station indices. Hairpins use
  a 2 mm distal-to-proximal return threshold. Full and subsampled neighbor
  statistics have different density and must be reported separately.
* drift_control projects actual 3D directions into six synthetic views, with
  known ±2 px shifts, distractors and candidate perturbations. Both methods
  use a top-six medoid. The patch variant takes max confidence-weighted
  absolute alignment over valid 5×5 pixels. This is a controlled robustness
  test, with no claims about real camera drift.

## Library boundaries

The experiments apply the operators for which the supplied archives have
the required evidence. The other operators are separate entry points with
synthetic controls. In particular an already fused axis field contains no
per-camera visibility counts or trace fragments. Do not invent that evidence.

| Module | Use and limits |
| --- | --- |
| path_flux, interior_flow | CPU path budgets, posterior field and sampled direction correction. Low visibility is an OR rule within anatomy. The four-guide blend interpolates in optional local frames and switches toward the nearest guide as coherence falls. |
| drift_flow | Projected patch votes, axial medoid, finite cylinder suppression and local enclosure, linking and overlap passes. Stitch unrooted trace sets only. Pairwise testing is quadratic in local fragment count. |
| scalp_uv | Superior-pole equal-area chart with fixed inferior antipode convention, face Jacobians, persistent barycentric seats, Darboux frames, Dijkstra cap and conservative subdivision lift bound. A single spherical chart cannot be bijective at both poles. |
| root_throat | Potential-gradient launches, whorl fallback, spiral reseating, part roll, matched seats and arches. Reseating requires a projection callback to enforce the actual mesh and artist domain. |
| precision_refine, finish_fields | Free-end Cholesky solve, local turn projection, tangent circles and three directed slots per voxel. Sheet attraction removes longitudinal drift and regularizes the displacement along each shaft. A frozen spatial graph encodes u=(I+λL)x. Decode with that same graph. |
| macro_guides | Local tangent-gated extrinsic means, lazy facility selection, conservative cubic chord conflicts and monotone binding. Candidate pool capped at 1,024. The conflict test concerns representative guides only. |
| xpbd_settle | Offline guide proposals, optional step projection, reciprocal mates, conformal skinning and complete-path backtracking. The benchmark applies collision constraints on the final physical fibers, with two pinned stations. Recheck after quantization. |

For a turn ceiling θ*, set vertex slack σ=max(0,θ*−θ). Each edge of length
l gets endpoint budgets ½l sin(min(σ_left,σ_right)/2). Take the tighter
incident budget and the clearance allowance. The difference of the endpoint
moves has norm at most twice the budget, so its angular effect is bounded by
half the slack. Two adjacent edges cannot exhaust more than the total slack.
This freezes an existing kink for a dedicated repair, and applies only to
that displacement step. Recheck after later projections.
