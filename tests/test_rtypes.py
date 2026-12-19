import math

from rust_in_time import rtypes
from rust_in_time.rtypes import decode, encode, rust_type, strict_equal, type_of, unify


def test_type_of_scalars_and_containers():
    assert type_of(1) == "int"
    assert type_of(True) == "bool"
    assert type_of(1.0) == "float"
    assert type_of("x") == "str"
    assert type_of([1, 2]) == "list[int]"
    assert type_of([]) == "list[?]"
    assert type_of([1, "a"]) == "Any"[:0] + "list[Any]"
    assert type_of({"a": [1.0]}) == "dict[str, list[float]]"
    assert type_of((1, "a")) == "tuple[int, str]"
    assert type_of([1, None]) == "list[int|None]"
    assert type_of(object()) == "Any"


def test_unify():
    assert unify("list[?]", "list[int]") == "list[int]"
    assert unify("int", "float") == "Any"
    assert unify("None", "int") == "int|None"
    assert unify("dict[str, ?]", "dict[str, int]") == "dict[str, int]"


def test_rust_type_and_support():
    assert rust_type("list[int]") == "Vec<i64>"
    assert rust_type("dict[str, list[float]]") == "IndexMap<String, Vec<f64>>"
    assert rust_type("tuple[int]") == "(i64,)"
    assert rust_type("int|None") == "Option<i64>"
    assert rtypes.is_supported("dict[str, int]")
    assert not rtypes.is_supported("dict[float, int]")  # f64 is not Hash
    assert not rtypes.is_supported("list[Any]")
    assert rtypes.is_supported("None", as_return=True)
    assert not rtypes.is_supported("None")


def test_codec_roundtrip_exact():
    v = [1, 2**80, -0.0, 0.1, float("inf"), (1, "x"), {1: [True, None]}, "é"]
    back = decode(encode(v))
    assert strict_equal(back, v)
    nan = decode(encode(float("nan")))
    assert math.isnan(nan)


def test_strict_equal():
    assert strict_equal([1, 2.0], [1, 2.0])
    assert not strict_equal(1, 1.0)
    assert not strict_equal(1, True)
    assert not strict_equal(0.0, -0.0)
    assert strict_equal(float("nan"), float("nan"))
    assert not strict_equal({"a": 1, "b": 2}, {"b": 2, "a": 1})  # order matters


def test_strict_equal_fractions():
    from fractions import Fraction

    class Unreduced(Fraction):
        """Like NLTK's bleu_score.Fraction: keeps the unreduced parts, and its __eq__ is wrong for them."""

        def __new__(cls, num, den):
            self = super().__new__(cls, num, den)
            self._num, self._den = num, den
            return self

        @property
        def numerator(self):
            return self._num

        @property
        def denominator(self):
            return self._den

    assert Unreduced(2, 4) != Unreduced(2, 4)            # the broken __eq__ being worked around
    assert strict_equal(Unreduced(2, 4), Unreduced(2, 4))
    assert not strict_equal(Unreduced(2, 4), Unreduced(1, 2))  # same value, different observable parts
    assert strict_equal(Fraction(2, 4), Fraction(1, 2))
    assert not strict_equal(Fraction(1, 2), Unreduced(1, 2))   # exact type still matters
