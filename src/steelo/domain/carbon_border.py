"""Shared per-tonne border adjustment for dispatch and prospective valuation."""


def carbon_border_adjustment(
    *,
    embedded_emissions: float,
    carbon_paid: float,
    destination_price: float,
    destination_covered: bool,
    source_covered: bool = False,
    export_rebates: bool = False,
    exempt: bool = False,
) -> float:
    """Return USD/t product, with exemptions/coverage resolved by the caller.

    Carbon already paid includes source and upstream payments. Export rebates
    preserve the trade model's existing convention; disabled by default.
    """
    if exempt:
        return 0.0
    difference = embedded_emissions * destination_price - carbon_paid
    charge = max(0.0, difference) if destination_covered else 0.0
    rebate = min(0.0, difference) if export_rebates and source_covered else 0.0
    return charge + rebate
