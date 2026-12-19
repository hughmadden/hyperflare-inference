/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign API-A regression test: Samsung/One UI EXIF LONG orientation and
//! out-of-range values matching Pillow's exif_transpose behavior.

use super::{ImageLimits, RgbImage, orientation, tests::processor};
use std::{fs, path::PathBuf};

fn exif_typed(kind: u16, value: u32, little: bool) -> Vec<u8> {
    let u16_bytes = |n: u16| {
        if little {
            n.to_le_bytes()
        } else {
            n.to_be_bytes()
        }
    };
    let u32_bytes = |n: u32| {
        if little {
            n.to_le_bytes()
        } else {
            n.to_be_bytes()
        }
    };
    let mut data = if little {
        b"II".to_vec()
    } else {
        b"MM".to_vec()
    };
    data.extend(u16_bytes(42));
    data.extend(u32_bytes(8));
    data.extend(u16_bytes(1));
    data.extend(u16_bytes(0x112));
    data.extend(u16_bytes(kind));
    data.extend(u32_bytes(1));
    if kind == 3 {
        data.extend(u16_bytes(value as u16));
        data.extend([0; 2]);
    } else {
        data.extend(u32_bytes(value));
    }
    data.extend([0; 4]);
    data
}

fn samsung_tiff(value: u32) -> Vec<u8> {
    // Samsung One UI screenshots write IFD0 with ImageWidth, ImageLength,
    // Software, the Exif sub-IFD pointer, and finally the orientation as a
    // count-one LONG, with value 0 on some devices.
    let entry = |tag: u16, kind: u16, count: u32, value: u32| -> [u8; 12] {
        let mut bytes = [0; 12];
        bytes[..2].copy_from_slice(&tag.to_be_bytes());
        bytes[2..4].copy_from_slice(&kind.to_be_bytes());
        bytes[4..8].copy_from_slice(&count.to_be_bytes());
        if kind == 3 {
            bytes[8..10].copy_from_slice(&(value as u16).to_be_bytes());
        } else {
            bytes[8..12].copy_from_slice(&value.to_be_bytes());
        }
        bytes
    };
    let ifd0_entries = [
        entry(0x0100, 3, 1, 1080),
        entry(0x0101, 3, 1, 577),
        entry(0x0131, 2, 39, 92),
        entry(0x8769, 4, 1, 74),
        entry(0x0112, 4, 1, value),
    ];
    let exif_ifd = [entry(0x9003, 2, 20, 131)];
    let mut data = b"MM".to_vec();
    data.extend(42u16.to_be_bytes());
    data.extend(8u32.to_be_bytes());
    data.extend(u16::try_from(ifd0_entries.len()).unwrap().to_be_bytes());
    data.extend(ifd0_entries.concat());
    data.extend(0u32.to_be_bytes());
    data.extend(u16::try_from(exif_ifd.len()).unwrap().to_be_bytes());
    data.extend(exif_ifd.concat());
    data.extend(0u32.to_be_bytes());
    data.extend([b'2'; 38]);
    data.push(0);
    data.extend([b'2'; 19]);
    data.push(0);
    data
}

fn app1(tiff: &[u8]) -> Vec<u8> {
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
    jpeg.extend(u16::try_from(tiff.len() + 8).unwrap().to_be_bytes());
    jpeg.extend(b"Exif\0\0");
    jpeg.extend(tiff);
    jpeg
}

fn splice_exif(jpeg: &[u8], tiff: &[u8]) -> Vec<u8> {
    let mut out = app1(tiff);
    out.extend(&jpeg[2..]);
    out
}

#[test]
fn t030_exif_long_orientation_and_out_of_range_values_decode() {
    for little in [false, true] {
        for kind in [3, 4] {
            for value in 1..=8u32 {
                let data = exif_typed(kind, value, little);
                assert_eq!(
                    orientation::exif_orientation(&data).unwrap(),
                    value as u16,
                    "kind={kind} little={little} value={value}"
                );
            }
            for value in [0, 9, u32::from(u16::MAX), u32::MAX] {
                assert_eq!(
                    orientation::exif_orientation(&exif_typed(kind, value, little))
                        .unwrap_or_else(|error| panic!(
                            "kind={kind} little={little} value={value} should mean unrotated: {error}"
                        )),
                    1,
                    "kind={kind} little={little} value={value}"
                );
            }
        }
    }

    // Other metadata kinds, duplicate orientation entries (regardless of
    // order or whether the first value is out of range), and truncated
    // directories remain rejected.
    for (offset, values) in [
        (0, vec![0, 0]),
        (2, vec![0, 0]),
        (4, vec![255; 4]),
        (8, vec![255; 2]),
        (12, vec![5, 0]),
        (14, vec![2, 0, 0, 0]),
    ] {
        let mut data = exif_typed(3, 1, true);
        data[offset..offset + values.len()].copy_from_slice(&values);
        assert!(
            orientation::exif_orientation(&data).is_err(),
            "malformed EXIF offset {offset} must reject"
        );
    }
    for (kind, first, second) in
        [(3u16, 0u16, 0u16), (3, 0, 6), (3, 6, 0), (4, 0, 6), (4, 6, 0)]
    {
        let mut duplicate = exif_typed(kind, u32::from(first), true);
        duplicate[8] = 2;
        let entry = duplicate[10..22].to_vec();
        duplicate.splice(22..22, entry);
        let bytes = if kind == 3 {
            u16::from(second).to_le_bytes().to_vec()
        } else {
            u32::from(second).to_le_bytes().to_vec()
        };
        duplicate[30..30 + bytes.len()].copy_from_slice(&bytes);
        assert!(
            orientation::exif_orientation(&duplicate).is_err(),
            "duplicate orientation kind={kind} {first}/{second} must reject"
        );
    }

    // Samsung-style IFD0 through both the TIFF parser and the JPEG segment walk.
    assert_eq!(
        orientation::exif_orientation(&samsung_tiff(0)).unwrap_or_else(|error| panic!(
            "Samsung LONG value 0 must decode as unrotated: {error}"
        )),
        1
    );
    assert_eq!(
        orientation::jpeg_orientation(&app1(&samsung_tiff(0))).unwrap_or_else(|error| panic!(
            "Samsung JPEG LONG value 0 must decode as unrotated: {error}"
        )),
        1
    );
    assert_eq!(
        orientation::exif_orientation(&samsung_tiff(6)).unwrap_or_else(|error| panic!(
            "Samsung LONG value 6 must decode as orientation 6: {error}"
        )),
        6
    );
    assert_eq!(
        orientation::jpeg_orientation(&app1(&samsung_tiff(6))).unwrap_or_else(|error| panic!(
            "Samsung JPEG LONG value 6 must decode as orientation 6: {error}"
        )),
        6
    );

    // Production decode path: splice the Samsung APP1 onto the EXIF-free JPEG fixture.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/frontend");
    let bytes = fs::read(root.join("jpeg-exif-inputs/RGB-0-2.jpg")).unwrap();
    let processor = processor(ImageLimits::default());
    let plain = processor.decode_jpeg(&bytes).unwrap();
    let decoded = processor
        .decode_jpeg(&splice_exif(&bytes, &samsung_tiff(0)))
        .unwrap_or_else(|error| panic!(
            "decode_jpeg must accept Samsung LONG orientation 0: {error}"
        ));
    assert_eq!(
        (decoded.width(), decoded.height()),
        (plain.width(), plain.height())
    );
    assert_eq!(decoded.pixels(), plain.pixels());
    let rotated = processor
        .decode_jpeg(&splice_exif(&bytes, &samsung_tiff(6)))
        .unwrap_or_else(|error| panic!(
            "decode_jpeg must accept Samsung LONG orientation 6: {error}"
        ));
    let expected = orientation::orient(
        RgbImage::new(plain.width(), plain.height(), plain.pixels().to_vec()).unwrap(),
        6,
    );
    assert_eq!(
        (rotated.width(), rotated.height()),
        (expected.width(), expected.height())
    );
    assert_eq!(rotated.pixels(), expected.pixels());
}
