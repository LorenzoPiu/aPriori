CTR Summer Program, Stanford 2026
=================================

**Title:**
*Uncertainty-aware deep learning for turbulent combustion closures*

**Event:**
`20th Biennial Summer Program, Center for Turbulence Research (CTR) <https://ctr.stanford.edu/>`_.

**Location:** Stanford University, California, USA

**Date:** 24th July 2026

**Authors:**
Lorenzo Piu, Temistocle Grenga, Diego Rossinelli, Salvatore Iavarone,
Hongchao Chu, Heinz Pitsch, Alessandro Parente

**Full article**

The work was published in the `Proceedings of the 2026 Summer Program <https://ctr.stanford.edu/publications/proceedings-summer-program/proceedings-2026-summer-program>`_
(Stanford University, pp. 87–97) under the title *Uncertainty-aware deep
learning for turbulent combustion closures in large eddy simulations*.

`Read the full article (PDF) <https://web.stanford.edu/group/ctr/ctrsp26/i08_Piu.pdf>`_.

.. Optional slides: uncomment the following block and remove one level of
   indentation when the presentation PDF is ready for public distribution.

**Slides:**
:download:`Download presentation (PDF) </_static/pdf/CTRSP2026-final.pdf>`

.. raw:: html

  <div style="display:flex; justify-content:center; margin-top:1em;">
      <iframe
          src="../_static/pdf/CTRSP2026-final.pdf"
          width="100%"
          height="500px"
          title="CTR Summer Program 2026 presentation"
          style="border:1px solid #ddd; border-radius:8px;">
      </iframe>
  </div>

Overview
--------

This work introduces **confidence-aware neural networks (CANNs)** to improve
both the accuracy and reliability of turbulent combustion closures for Large
Eddy Simulation (LES).

Deep learning can significantly improve the prediction of filtered reaction
rates when representative high-fidelity data are available. However, the
accuracy of neural networks can deteriorate rapidly when extrapolation is
required, particularly in combustion modeling, where training data from
Direct Numerical Simulation (DNS) are scarce.

Rather than relying exclusively on either a physics-based or a data-driven
closure, we developed a method that uses predictive uncertainty to determine
when greater reliance should be placed on each model.

Hybrid Combustion Closure
-------------------------

The physics-based reference is the **Partially Stirred Reactor (PaSR)**
model, which estimates the cell reacting fraction from the characteristic
chemical and turbulent mixing timescales:

.. math::

   \gamma_{\mathrm{PaSR}} = \frac{\tau_c}{\tau_c + \tau_m}.

A neural network is trained to predict an alternative reacting fraction
:math:`\gamma_{\mathrm{NN}}` from filtered DNS data. The hybrid closure
combines the two predictions locally:

.. math::

   \gamma = (1-\alpha)\gamma_{\mathrm{PaSR}}
   + \alpha\gamma_{\mathrm{NN}},

   \qquad
   \overline{\dot{\omega}}_k =
   \gamma\,\overline{\dot{\omega}}_{k,\mathrm{QLFR}}.

Here, QLFR denotes the quasi-laminar finite-rate model, and
:math:`\alpha` represents the confidence in the data-driven prediction.

Automatic Definition of Model Confidence
----------------------------------------

The main novelty of the proposed approach is the definition of a confidence
function without prescribing an arbitrary uncertainty threshold.

Two sources of predictive uncertainty are estimated using deep ensembles of
probabilistic neural networks:

- **Aleatoric uncertainty** (:math:`\sigma_{\mathrm a}`), associated with the
  variability of the target given the available input variables.
- **Epistemic uncertainty** (:math:`\sigma_{\mathrm e}`), estimated from
  disagreement among independently trained ensemble members.

Using the aleatoric variance as a reference scale, confidence is defined as

.. math::

   \alpha(\mathbf{x}) =
   \frac{1}{1+\left(\sigma_{\mathrm e}(\mathbf{x}) /
   \sigma_{\mathrm a}(\mathbf{x})\right)^2}.

When epistemic uncertainty is small relative to aleatoric uncertainty, the
neural network dominates the prediction. As their ratio increases, the
hybrid closure progressively reverts to PaSR. Both models receive equal
weight when the two uncertainties coincide.

The confidence function is motivated by inverse-variance weighting against
an ideal reference estimator at the irreducible error floor. It does not
require knowledge of the actual PaSR prediction error and does not imply
that the resulting blend is optimal for that specific closure.

DNS Dataset and Training Strategy
---------------------------------

The methodology is assessed *a priori* using DNS of turbulent lean premixed
hydrogen--air slot flames. The five global equivalence ratios are

.. math::

   \phi_g \in \{0.35, 0.4, 0.5, 0.6, 0.7\}.

The neural networks are trained exclusively on the :math:`\phi_g=0.7`
case. The remaining flames provide tests of generalization to leaner
conditions, characterized by increasingly important differential-diffusion
and thermodiffusive effects.

The DNS fields, available through BLASTNet, are filtered and post-processed
using **aPriori**, with :math:`\Delta/\eta \approx 12` for all cases.
This allows the comparison to focus on changes in combustion conditions
rather than filter width.

Performance of the Hybrid Closure
---------------------------------

The main result of the presentation is the comparison of the physics-based,
data-driven and hybrid closures across the five equivalence ratios.

- At the training condition (:math:`\phi_g=0.7`), the neural network reduces
  the squared prediction error of the filtered heat release rate by
  approximately two orders of magnitude compared with PaSR. The hybrid
  closure retains this accuracy.
- At :math:`\phi_g=0.6`, for the unscaled mixture fraction configuration,
  the hybrid model benefits from local blending: it favors the neural
  network in the flame front and PaSR in the post-flame region, achieving
  a lower error than either individual model in the presentation results.
- At :math:`\phi_g=0.5`, the confidence remains too high in some regions,
  resulting in a slight increase in error relative to PaSR.
- Under the strongest extrapolation conditions, the hybrid model approaches
  PaSR, avoiding the large errors observed with the standalone neural
  network.

Interpolation and Extrapolation in the Input Space
--------------------------------------------------

An important distinction is made between generalization to unseen physical
conditions and extrapolation in the neural network's input space.

Two representations of the Bilger mixture fraction are investigated:

- :math:`\tilde{Z}`, which retains information about the nominal mixture
  composition and separates the input distributions of the different flames.
- :math:`\tilde{Z}_c`, a scaled mixture fraction that describes local
  deviations from the nominal composition induced by differential diffusion.

With the scaled representation, the training and testing distributions
largely overlap. Consequently, inference at unseen equivalence ratios can
still correspond to interpolation in the input space. With the unscaled
representation, the distributions become more separated and the network
must extrapolate.

In the tests presented, the epistemic-to-aleatoric uncertainty ratio increases
with the generalization error, allowing the CANN to distinguish between these
two situations. The proceedings paper also shows that blending can be
conservative: when the scaled-input network generalizes well, introducing a
physics-based contribution may slightly reduce its accuracy.

Key Findings
------------

- Deep learning can substantially improve the accuracy of existing combustion
  closures where representative training data are available.
- Comparing epistemic and aleatoric uncertainty provides a dimensionless
  measure of model confidence without a prescribed uncertainty threshold.
- The representation of the input variables is essential to understanding
  whether the network is interpolating or extrapolating.
- Confidence-aware blending mitigates large extrapolation errors in the
  tested conditions while largely retaining the accuracy of the learned
  closure.

Perspective
-----------

The broader perspective of this work is to reconsider the respective roles
of physics and machine learning in scientific modeling. Instead of asking
neural networks to generalize reliably to every possible condition, we exploit
their regression capabilities where sufficient data are available and use
physics-based models as a fallback where confidence in the learned mapping
is low. Deep learning then becomes only a controlled enhancement to existing 
physics-based models, and the main neural network's requirement is moved from 
**generalization** to the **identification** of regions of scarce data coverage.

The results presented here constitute an *a priori* assessment. Future work
will investigate the behavior of the hybrid closure *a posteriori* in LES.

Acknowledgments
---------------

This work was supported by the Center for Turbulence Research Summer Program.
Lorenzo Piu has received funding from the European Union's Horizon Europe
research and innovation programme under the Marie Skłodowska-Curie grant
agreement No 101072779 (ENCODING).
The results of this publication/presentation reflect only the authors' view
and do not necessarily reflect those of the European Union.
The European Union cannot be held responsible for them.
