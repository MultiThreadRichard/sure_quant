import torch

from component.int4 import pack_signed_int4, unpack_signed_int4


def test_pack_unpack_roundtrip_covers_full_range():
    values = torch.arange(-8, 8, dtype=torch.int8).repeat(6, 4)
    packed = pack_signed_int4(values)
    assert packed.shape == (6, 32)
    assert packed.dtype == torch.uint8
    assert torch.equal(unpack_signed_int4(packed), values)


def test_low_nibble_is_even_column():
    codes = torch.tensor([[1, -2]], dtype=torch.int8)
    packed = pack_signed_int4(codes)
    assert int(packed[0, 0]) == (1 & 0xF) | ((-2 & 0xF) << 4)


def test_random_roundtrip_matches_reference_layout():
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(-8, 8, (33, 256), generator=generator, dtype=torch.int8)
    packed = pack_signed_int4(codes)
    nibbles = torch.empty(33, 256, dtype=torch.uint8)
    nibbles[:, 0::2] = packed & 0xF
    nibbles[:, 1::2] = packed >> 4
    signed = nibbles.to(torch.int16)
    signed[signed >= 8] -= 16
    assert torch.equal(signed.to(torch.int8), codes)
    assert torch.equal(unpack_signed_int4(packed), codes)
