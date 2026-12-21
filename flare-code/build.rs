/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

fn main() {
    println!("cargo:rerun-if-changed=../helios/proto/continuations.proto");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_TEST_SERVER");
    let build_server = std::env::var_os("CARGO_FEATURE_TEST_SERVER").is_some();
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(build_server)
        .compile_protos(&["../helios/proto/continuations.proto"], &["../helios/proto"])
        .expect("compile continuations gRPC protobuf schema");
}
