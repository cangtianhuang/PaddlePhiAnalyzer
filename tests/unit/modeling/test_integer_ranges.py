from paddle_phi_analyzer.modeling.integer_ranges import (
    IntegerDomain,
    IntegerRange,
    domain_for_type,
    interval_fits,
    interval_for_operator,
)
from paddle_phi_analyzer.modeling.ir import MachineIntegerType


def test_domains_preserve_width_and_signedness():
    assert domain_for_type(MachineIntegerType(32, True)) == IntegerDomain(
        32, True
    )
    assert domain_for_type('const unsigned int &') == IntegerDomain(32, False)
    assert domain_for_type('dependent type') is None


def test_interval_arithmetic_uses_cxx_truncating_division():
    result = interval_for_operator('/', IntegerRange(-5, 5), IntegerRange(2, 2))

    assert result == IntegerRange(-2, 2)


def test_interval_fits_checks_both_bounds():
    domain = IntegerDomain(8, True)

    assert interval_fits(IntegerRange(-128, 127), domain)
    assert not interval_fits(IntegerRange(-129, 127), domain)
    assert not interval_fits(IntegerRange(0, 255), domain)


def test_remainder_range_tracks_cxx_sign_of_numerator():
    assert interval_for_operator(
        '%', IntegerRange(8, 12), IntegerRange(2, 5)
    ) == IntegerRange(0, 4)
    assert interval_for_operator(
        '%', IntegerRange(-12, -8), IntegerRange(2, 5)
    ) == IntegerRange(-4, 0)
    assert interval_for_operator(
        '%', IntegerRange(-12, 12), IntegerRange(-5, -2)
    ) == IntegerRange(-4, 4)


def test_remainder_with_possible_zero_divisor_is_unknown():
    assert (
        interval_for_operator('%', IntegerRange(-10, 10), IntegerRange(-1, 1))
        is None
    )
