# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
from ignition.preparation import contract, runtime_core_pb2 as wire


class CodecLayoutTest(unittest.TestCase):
    def test_a_recipe_without_physical_views_stays_raw(self):
        pool = SimpleNamespace(layout=SimpleNamespace(row_bytes=32))
        self.assertIsNone(contract.codec_layout(pool, [], {}))

    def test_only_a_recipe_declaration_selects_the_packet_profile(self):
        row = SimpleNamespace(name="layer0.recurrent", shape=(1, 128, 128), dtype="torch.float32",
                              offset=256, nbytes=65536)
        pool = SimpleNamespace(layout=SimpleNamespace(regions=[row]))
        name = "cache.0.main_k_cache"

        class Page:
            shape = (4, 64, 2, 256)
            dtype = "torch.float8_e4m3fn"

            def __getitem__(self, index):
                return SimpleNamespace(is_contiguous=lambda: True, numel=lambda: 32768)

            def element_size(self):
                return 1

        regions = [dict(storage=contract.state_view(name, 32768))]
        self.assertIsNone(contract.codec_layout(pool, regions, {name: Page()}))
        encodings = {row.name: 1, name: 42}
        encoded = contract.codec_layout(pool, regions, {name: Page()},
                                        field_encoding=lambda field, dtype, shape: encodings[field])
        layout = ParseDict(encoded, wire.CodecLayout())
        self.assertEqual(layout.revision, 1)
        self.assertEqual([(f.buffer, f.offset, f.length, f.encoding) for f in layout.fields],
                         [("state_pool", 256, 65536, 1), (name, 0, 32768, 42)])

    def test_latent576_page_serializes_encoding_48(self):
        row = SimpleNamespace(name="layer0.latent", shape=(128 * 576,), dtype="torch.uint8",
                              offset=0, nbytes=73728)
        pool = SimpleNamespace(layout=SimpleNamespace(regions=[row]))
        name = "cache.layer0.latent"

        class LatentPage:
            shape = (4, 128, 576)
            dtype = "torch.float8_e4m3fn"

            def __getitem__(self, index):
                return SimpleNamespace(is_contiguous=lambda: True, numel=lambda: 73728)

            def element_size(self):
                return 1

        regions = [dict(storage=contract.state_view(name, 73728))]
        encoded = contract.codec_layout(
            pool,
            regions,
            {name: LatentPage()},
            field_encoding=lambda field, dtype, shape: 48 if (
                shape == (128, 576) or shape == (73728,)
            ) else 0,
        )
        layout = ParseDict(encoded, wire.CodecLayout())
        self.assertEqual(layout.revision, 1)
        self.assertEqual(
            [(f.buffer, f.offset, f.length, f.encoding) for f in layout.fields],
            [("state_pool", 0, 73728, 48), (name, 0, 73728, 48)],
        )

    def test_codec_encoding_enum_matches_selene_ids_and_geometry(self):
        expected = {
            contract.CodecEncoding.BYTES: (0, 1, 1),
            contract.CodecEncoding.FLOAT32_MATRIX_128: (1, 65_536, 4),
            contract.CodecEncoding.BFLOAT16: (2, 2, 1),
            contract.CodecEncoding.CONVOLUTION_20: (20, 20, 1),
            contract.CodecEncoding.CONVOLUTION_32: (32, 32, 1),
            contract.CodecEncoding.LATENT_528: (40, 135_168, 1),
            contract.CodecEncoding.INDEX_132: (41, 8_448, 1),
            contract.CodecEncoding.FP8_PAGE_512: (42, 32_768, 1),
            contract.CodecEncoding.WINDOW_FP4: (45, 33_792, 1),
            contract.CodecEncoding.LATENT_FP4: (47, 18_432, 1),
            contract.CodecEncoding.LATENT_576: (48, 73_728, 1),
        }
        self.assertEqual(set(contract.CodecEncoding), set(expected))
        for member, (wire_id, block_bytes, alignment) in expected.items():
            self.assertEqual(int(member), wire_id)
            self.assertEqual(member.block_bytes, block_bytes)
            self.assertEqual(member.offset_alignment, alignment)

    def test_continuation_state_region_is_not_duplicated_and_selects_row_buffer(self):
        rows = [
            SimpleNamespace(name="consumed_tokens", shape=(1,), dtype="torch.int64", offset=65536, nbytes=8),
            SimpleNamespace(name="layer0.recurrent", shape=(1, 128, 128), dtype="torch.float32", offset=0, nbytes=65536),
        ]
        pool = SimpleNamespace(layout=SimpleNamespace(regions=rows, row_bytes=65792))
        page_name = "cache.layer0.key"

        class Page:
            shape = (4, 64, 512)
            dtype = "torch.uint8"

            def __getitem__(self, index):
                return SimpleNamespace(is_contiguous=lambda: True, numel=lambda: 32768)

            def element_size(self):
                return 1

        continuation_region = dict(
            kind=wire.CONTINUATION_STATE,
            storage=contract.state_view("custom_state", 65792),
            tokens_per_record=1,
            window_tokens=0,
        )
        page_region = dict(
            kind=wire.PAGED_KEY_VALUE,
            storage=contract.state_view(page_name, 32768),
            tokens_per_record=64,
            window_tokens=0,
        )
        # Even when buffers omits "custom_state" or includes it, CONTINUATION_STATE
        # is never treated as a paged plane and row fields are sorted by offset.
        for extra in ({}, {"custom_state": Page()}):
            encoded = contract.codec_layout(
                pool,
                [continuation_region, page_region],
                {page_name: Page(), **extra},
                field_encoding=contract.default_field_encoding,
            )
            layout = ParseDict(encoded, wire.CodecLayout())
            self.assertEqual(
                [(f.buffer, f.offset, f.length, f.encoding) for f in layout.fields],
                [
                    ("custom_state", 0, 65536, int(contract.CodecEncoding.FLOAT32_MATRIX_128)),
                    ("custom_state", 65536, 8, int(contract.CodecEncoding.BYTES)),
                    (page_name, 0, 32768, int(contract.CodecEncoding.BYTES)),
                ],
            )

    def test_rejects_invalid_encodings_block_sizes_alignment_and_duplicates(self):
        row = SimpleNamespace(name="layer0.recurrent", shape=(1, 128, 128), dtype="torch.float32",
                              offset=0, nbytes=65536)
        pool = SimpleNamespace(layout=SimpleNamespace(regions=[row], row_bytes=65536))

        class HalfPage:
            shape = (4, 64, 1, 256)
            dtype = "torch.float8_e4m3fn"

            def __getitem__(self, index):
                return SimpleNamespace(is_contiguous=lambda: True, numel=lambda: 16384)

            def element_size(self):
                return 1

        page_region = dict(kind=wire.PAGED_KEY_VALUE, storage=contract.state_view("cache.0.k", 16384))
        with self.assertRaisesRegex(ValueError, "unsupported codec encoding"):
            contract.codec_layout(pool, [], {}, field_encoding=lambda *_: 99)
        with self.assertRaisesRegex(ValueError, "integer CodecEncoding"):
            contract.codec_layout(pool, [], {}, field_encoding=lambda *_: True)
        with self.assertRaisesRegex(ValueError, "block size 32768"):
            contract.codec_layout(
                pool,
                [page_region],
                {"cache.0.k": HalfPage()},
                field_encoding=lambda name, *_: (
                    contract.CodecEncoding.FP8_PAGE_512
                    if name == "cache.0.k"
                    else contract.CodecEncoding.FLOAT32_MATRIX_128
                ),
            )
        misaligned = SimpleNamespace(name="layer0.recurrent", shape=(1, 128, 128), dtype="torch.float32",
                                     offset=2, nbytes=65536)
        with self.assertRaisesRegex(ValueError, "not aligned to 4 bytes"):
            contract.codec_layout(
                SimpleNamespace(layout=SimpleNamespace(regions=[misaligned], row_bytes=65540)),
                [],
                {},
                field_encoding=contract.default_field_encoding,
            )
        with self.assertRaisesRegex(ValueError, "duplicate codec layout buffer"):
            contract.codec_layout(
                pool,
                [page_region, page_region],
                {"cache.0.k": HalfPage()},
                field_encoding=contract.default_field_encoding,
            )
        with self.assertRaisesRegex(ValueError, "disagrees with CONTINUATION_STATE"):
            contract.codec_layout(
                pool,
                [dict(kind=wire.CONTINUATION_STATE, storage=contract.state_view("state_pool", 65536))],
                {},
                field_encoding=contract.default_field_encoding,
                state_buffer="other_state",
            )
        overlap = [
            SimpleNamespace(name="a", shape=(4,), dtype="torch.bfloat16", offset=0, nbytes=8),
            SimpleNamespace(name="b", shape=(4,), dtype="torch.bfloat16", offset=4, nbytes=8),
        ]
        with self.assertRaisesRegex(ValueError, "overlapping extent"):
            contract.codec_layout(
                SimpleNamespace(layout=SimpleNamespace(regions=overlap, row_bytes=16)),
                [],
                {},
                field_encoding=contract.default_field_encoding,
            )
        with self.assertRaisesRegex(ValueError, "collides with continuation state buffer"):
            contract.codec_layout(
                pool,
                [dict(kind=wire.PAGED_KEY_VALUE, storage=contract.state_view("state_pool", 16384))],
                {"state_pool": HalfPage()},
                field_encoding=contract.default_field_encoding,
            )
        with self.assertRaisesRegex(ValueError, "state_buffer must be a nonempty string"):
            contract.codec_layout(
                SimpleNamespace(layout=SimpleNamespace(row_bytes=32)),
                [],
                {},
                state_buffer="",
            )

    def test_accepts_integral_scalars_from_external_recipes(self):
        import numpy as np

        row = SimpleNamespace(
            name="layer0.recurrent",
            shape=(1, 128, 128),
            dtype="torch.float32",
            offset=np.int64(0),
            nbytes=np.int64(65536),
        )
        pool = SimpleNamespace(layout=SimpleNamespace(regions=[row], row_bytes=65536))
        encoded = contract.codec_layout(
            pool,
            [],
            {},
            field_encoding=lambda *_: np.int32(1),
        )
        layout = ParseDict(encoded, wire.CodecLayout())
        self.assertEqual(
            [(f.buffer, f.offset, f.length, f.encoding) for f in layout.fields],
            [("state_pool", 0, 65536, 1)],
        )

    def test_default_field_encoding_is_conservative(self):
        enc = contract.default_field_encoding
        E = contract.CodecEncoding
        self.assertEqual(enc("layer0.recurrent", "torch.float32", (4, 128, 128)), E.FLOAT32_MATRIX_128)
        self.assertEqual(enc("layer0.recurrent", "torch.bfloat16", (4, 128, 128)), E.BFLOAT16)
        self.assertEqual(enc("layer0.recurrent", "torch.float32", (4, 64, 64)), E.BYTES)
        self.assertEqual(enc("layer0.convolution", "torch.bfloat16", (10240, 10)), E.CONVOLUTION_20)
        self.assertEqual(enc("ple_convolution", "torch.bfloat16", (10240, 16)), E.CONVOLUTION_32)
        self.assertEqual(enc("layer0.convolution", "torch.bfloat16", (3, 6144)), E.BFLOAT16)
        self.assertEqual(enc("last_hidden", "torch.bfloat16", (4096,)), E.BFLOAT16)
        self.assertEqual(enc("consumed_tokens", "torch.int64", (1,)), E.BYTES)
        self.assertEqual(enc("cache.layer0.latent", "torch.uint8", (73728,)), E.BYTES)
        self.assertEqual(enc("cache.0.main_k_cache", "torch.float8_e4m3fn", (64, 2, 256)), E.BYTES)
