"""Optional calibration beyond the rounding of single projections (``orbitquant.gptq``).

``round_blocks`` rounds a whole model in order: every projection is calibrated on what the rounded
ones before it produce, and fitted to the output of the original block.

``measure_sensitivity`` estimates how much the rounding error of every projection changes the output
of the model, and ``plan_bits`` spends a fixed size where it lowers that change the most. Put the
resulting ``module_bits`` into ``OrbitQuantConfig``: rounding, conversion and loading then follow
it."""

from orbitquant.calibration.bits import expected_error, plan_bits
from orbitquant.calibration.blocks import round_blocks
from orbitquant.calibration.sensitivity import measure_sensitivity

__all__ = ["expected_error", "measure_sensitivity", "plan_bits", "round_blocks"]
