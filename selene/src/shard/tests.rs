/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */


    use super::*;
use std::net::TcpListener;
    use crate::testing::{StoppedCopier, geometry};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(super) fn directory(test: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("flare-shard-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    /// A staged transport without a staging pool: its disk thread runs truncates and unlinks.
    fn staged() -> Staged {
        let transfers = StoppedCopier::shared(&[geometry(64, &[("kv", 4096)], 4096)]).unwrap();
        Staged::new(
            None,
            transfers,
            DiskThread::start("flare-shard-test").unwrap(),
        )
    }

    pub(super) fn connected() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (client, listener.accept().unwrap().0)
    }

    fn record_file(directory: &Path, tokens: u64) -> PathBuf {
        let path = directory.join(record::file_name(&key(tokens, 0x5a)));
        std::fs::write(&path, vec![1u8; 8192]).unwrap();
        path
    }

    /// Poll until `count` events arrived, failing after a few seconds.
    fn events(transport: &mut Sharded, count: usize) -> Vec<TransportEvent> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut events = Vec::new();
        while events.len() < count {
            assert!(Instant::now() < deadline, "only {events:?} arrived");
            transport.poll(&mut events).unwrap();
            std::thread::sleep(IDLE);
        }
        events
    }

    /// Poll for a while and require that nothing was reported.
    fn quiet(transport: &mut Sharded) {
        let mut events = Vec::new();
        for _ in 0..50 {
            transport.poll(&mut events).unwrap();
            std::thread::sleep(IDLE);
        }
        assert!(events.is_empty(), "{events:?}");
    }

    fn reply(peer: &mut Link) -> (u8, Vec<u8>) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(frame) = peer.receive().unwrap() {
                return frame;
            }
            assert!(Instant::now() < deadline, "no frame arrived");
            std::thread::sleep(IDLE);
        }
    }

    #[test]
    fn rank_zero_reports_a_job_after_every_rank_and_unlinks_partial_stores() {
        let directory = directory("zero");
        let (zero, peer) = connected();
        let mut peer = Link::new(peer).unwrap();
        let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();

        // Rank zero's unlink finishes first; the job waits for the peer.
        let first = record_file(&directory, 128);
        transport.unlink(JobId(1), first.clone()).unwrap();
        let (tag, payload) = reply(&mut peer);
        let mut reader = Reader(&payload);
        assert_eq!((tag, reader.u64().unwrap()), (UNLINK, 1));
        assert_eq!(reader.text().unwrap(), name(&first).unwrap());
        quiet(&mut transport);
        assert!(!first.exists());
        peer.send(&encode_event(Kind::Unlinked, JobId(1), &Ok(0)))
            .unwrap();
        assert!(matches!(
            events(&mut transport, 1).as_slice(),
            [TransportEvent::Unlinked {
                id: JobId(1),
                result: Ok(())
            }]
        ));

        // A peer's failure fails the job and names the rank.
        let second = record_file(&directory, 256);
        transport.truncate(JobId(2), second.clone(), 4096).unwrap();
        assert_eq!(reply(&mut peer).0, TRUNCATE);
        peer.send(&encode_event(
            Kind::Truncated,
            JobId(2),
            &Err(invalid("disk full")),
        ))
        .unwrap();
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::Truncated {
                    id: JobId(2),
                    result: Err(error),
                },
            ] => {
                assert!(error.to_string().contains("rank 1: "), "{error}");
                assert!(error.to_string().contains("disk full"), "{error}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(std::fs::metadata(&second).unwrap().len(), 4096);

        // Rank zero wrote a record the peer failed to write: rank zero removes its file and
        // only then reports the store as failed. The peer, which wrote nothing, is not asked.
        let third = record_file(&directory, 384);
        transport.pending.insert(
            (Kind::Stored, JobId(3)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Ok(8192)), None],
                invalidated: false,
                path: Some(third.clone()),
                cleanup: None,
                header: None,
                started: Instant::now(),
            },
        );
        transport.record(Kind::Stored, JobId(3), 1, Err(invalid("no space")));
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::StoreInvalidated {
                    id: JobId(3),
                    error,
                },
            ] => {
                assert!(error.to_string().contains("no space"), "{error}");
            }
            other => panic!("{other:?}"),
        }
        assert!(!third.exists());

        // The peer wrote a record rank zero failed to write: the peer is asked to remove it,
        // with a job id outside the disk store's, and the failure waits for its answer.
        let fourth = record_file(&directory, 512);
        transport.pending.insert(
            (Kind::Stored, JobId(4)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Err(invalid("short write"))), None],
                invalidated: false,
                path: Some(fourth.clone()),
                cleanup: None,
                header: None,
                started: Instant::now(),
            },
        );
        transport.record(Kind::Stored, JobId(4), 1, Ok(8192));
        let (tag, payload) = reply(&mut peer);
        let mut reader = Reader(&payload);
        let internal = reader.u64().unwrap();
        assert_eq!(tag, UNLINK);
        assert!(internal >= INTERNAL_JOBS);
        assert_eq!(reader.text().unwrap(), name(&fourth).unwrap());
        quiet(&mut transport);
        peer.send(&encode_event(Kind::Unlinked, JobId(internal), &Ok(0)))
            .unwrap();
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::StoreInvalidated {
                    id: JobId(4),
                    error,
                },
            ] => {
                assert!(error.to_string().contains("short write"), "{error}");
            }
            other => panic!("{other:?}"),
        }

        // A cleanup unlink that itself fails leaves a file the index does not
        // charge for, so the failure names the rank that kept it.
        let sixth = record_file(&directory, 576);
        transport.pending.insert(
            (Kind::Stored, JobId(6)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Err(invalid("no space"))), None],
                invalidated: false,
                path: Some(sixth.clone()),
                cleanup: None,
                header: None,
                started: Instant::now(),
            },
        );
        transport.record(Kind::Stored, JobId(6), 1, Ok(8192));
        let (tag, payload) = reply(&mut peer);
        let mut reader = Reader(&payload);
        let internal = reader.u64().unwrap();
        assert_eq!(tag, UNLINK);
        peer.send(&encode_event(
            Kind::Unlinked,
            JobId(internal),
            &Err(invalid("directory is read-only")),
        ))
        .unwrap();
        match events(&mut transport, 1).as_slice() {
            [
                TransportEvent::StoreInvalidated {
                    id: JobId(6),
                    error,
                },
            ] => {
                let error = error.to_string();
                assert!(error.contains("no space"), "{error}");
                assert!(error.contains("cleanup unlink failed"), "{error}");
                assert!(error.contains("rank 1"), "{error}");
            }
            other => panic!("{other:?}"),
        }

        // When every write fails, the previous files remain usable.
        let seventh = record_file(&directory, 608);
        transport.pending.insert(
            (Kind::Stored, JobId(7)),
            Pending {
                kind: Kind::Stored,
                results: vec![Some(Err(invalid("write failed"))), None],
                invalidated: false,
                path: Some(seventh.clone()),
                cleanup: None,
                header: None,
                started: Instant::now(),
            },
        );
        transport.record(Kind::Stored, JobId(7), 1, Err(invalid("disk full")));
        assert!(matches!(
            events(&mut transport, 1).as_slice(),
            [TransportEvent::Stored {
                id: JobId(7),
                result: Err(_), ..
            }]
        ));
        assert!(seventh.exists());

        // A broken connection fails every job still waiting on that rank.
        let fifth = record_file(&directory, 640);
        transport.unlink(JobId(5), fifth).unwrap();
        assert_eq!(reply(&mut peer).0, UNLINK);
        drop(peer);
        // The peer may still be copying into the ids of the jobs it already
        // received, so the transport stops instead of reporting them failed.
        let mut reported = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let error = loop {
            assert!(
                Instant::now() < deadline,
                "the transport never noticed the broken link"
            );
            match transport.poll(&mut reported) {
                Ok(()) => std::thread::sleep(IDLE),
                Err(error) => break error,
            }
        };
        assert!(error.to_string().contains("rank 1"), "{error}");
        assert!(reported.is_empty(), "{reported:?}");
        assert!(
            transport
                .unlink(JobId(6), record_file(&directory, 768))
                .is_err()
        );
        // A poisoned transport never confirms its drain, so its staging and
        // transfer threads stay alive with it.
        assert!(transport.close().is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn peer_service_mirrors_jobs_into_its_own_directory_until_closed() {
        let zero_directory = directory("mirror-zero");
        let peer_directory = directory("mirror-peer");
        let (zero, peer) = connected();
        let lock = crate::testing::directory_lock(&peer_directory).unwrap();
        let service_directory = peer_directory.clone();
        let service = std::thread::spawn(move || {
            let mut peer = Peer {
                staged: staged(),
                directory: service_directory,
                fingerprint: [3; 16],
                geometry: vec![geometry(64, &[("kv", 4096)], 4096)],
                link: Link::new(peer).unwrap(),
                _lock: lock,
            };
            let outcome = peer.run();
            let (drained, shutdown) = peer.shutdown();
            if !drained {
                std::mem::forget(peer);
            }
            outcome.and(shutdown)
        });
        let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();
        let (ours, theirs) = (
            record_file(&zero_directory, 128),
            record_file(&peer_directory, 128),
        );
        let (kept_ours, kept_theirs) = (
            record_file(&zero_directory, 256),
            record_file(&peer_directory, 256),
        );
        transport.unlink(JobId(1), ours.clone()).unwrap();
        transport
            .truncate(JobId(2), kept_ours.clone(), 4096)
            .unwrap();
        let capture = key(134, 0x5a);
        let header = Header::new(
            &[geometry(64, &[("kv", 4096)], 4096)],
            [7; 32],
            [2; 16],
            capture,
            Some(key(128, 0x5a)),
            [0; 16],
            0,
            SystemTime::now(),
        )
        .unwrap()
        .with_capture_role(crate::CaptureRole::Endpoint);
        let file = record::file_name(&capture);
        transport
            .store_empty(
                JobId(3),
                header.clone(),
                zero_directory.join(record::temporary_name(&capture)),
                zero_directory.join(&file),
            )
            .unwrap();
        let mut events = events(&mut transport, 3);
        events.sort_by_key(|event| Kind::of(event).1);
        assert!(matches!(
            events.as_slice(),
            [
                TransportEvent::Unlinked {
                    id: JobId(1),
                    result: Ok(())
                },
                TransportEvent::Truncated {
                    id: JobId(2),
                    result: Ok(())
                },
                TransportEvent::Stored {
                    id: JobId(3),
                    result: Ok(_),
                    ..
                },
            ]
        ));
        for (directory, fingerprint) in [(&zero_directory, [2; 16]), (&peer_directory, [3; 16])] {
            let bytes = std::fs::read(directory.join(&file)).unwrap();
            assert_eq!(bytes.len() as u64, header.length(false));
            let stored = Header::decode(&bytes).unwrap();
            assert_eq!(stored.parent, header.parent);
            assert_eq!(stored.capture_role(), crate::CaptureRole::Endpoint);
            assert_eq!(stored.fingerprint, fingerprint);
        }
        assert!(!ours.exists() && !theirs.exists());
        assert_eq!(std::fs::metadata(&kept_ours).unwrap().len(), 4096);
        assert_eq!(std::fs::metadata(&kept_theirs).unwrap().len(), 4096);

        transport.close().unwrap();
        service.join().unwrap().unwrap();
        std::fs::remove_dir_all(zero_directory).unwrap();
        std::fs::remove_dir_all(peer_directory).unwrap();
    }

    fn key(tokens: u64, seed: u8) -> PrefixKey {
        PrefixKey {
            consumed_tokens: tokens,
            digest: [seed; 16],
        }
    }

    fn scanned(key: PrefixKey, parent: Option<PrefixKey>, row: bool, fingerprint: u8) -> Scanned {
        let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];
        let mut header = Header::new(
            &geometry,
            [7; 32],
            [fingerprint; 16],
            key,
            parent,
            [0; 16],
            2,
            UNIX_EPOCH + Duration::from_secs(1_000_000),
        )
        .unwrap();
        header.row_checksum = fingerprint as u64;
        Scanned {
            bytes: if row {
                header.length_with_row()
            } else {
                header.row_segment
            },
            path: PathBuf::from(record::file_name(&key)),
            header,
            row,
            modified: SystemTime::now(),
        }
    }

    #[test]
    fn an_unconfirmed_drain_is_reported_so_the_peer_keeps_its_staging() {
        let directory = directory("drain");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let (zero, peer) = connected();
        let mut peer = Peer {
            staged: staged(),
            directory,
            fingerprint: [3; 16],
            geometry: vec![geometry(64, &[("kv", 4096)], 4096)],
            link: Link::new(peer).unwrap(),
            _lock: lock,
        };
        // The link failed, so the peer cannot report that it drained. The
        // caller must retain the transport rather than release its staging
        // under copies that may still run.
        peer.link.fail(invalid("rank zero closed the connection"));
        let (drained, result) = peer.shutdown();
        assert!(drained, "staged transport drained cleanly despite broken link");
        assert!(result.is_err(), "cannot report CLOSED over broken link");
        drop(zero);
    }

    #[test]
    fn a_job_past_its_deadline_stops_the_transport() {
        let (zero, _peer) = connected();
        let mut transport = Sharded::new(staged(), vec![Link::new(zero).unwrap()]).unwrap();
        transport.pending.insert(
            (Kind::Unlinked, JobId(7)),
            Pending {
                kind: Kind::Unlinked,
                results: vec![Some(Ok(0)), None],
                invalidated: false,
                path: None,
                cleanup: None,
                header: None,
                started: Instant::now() - JOB_TIMEOUT - Duration::from_secs(1),
            },
        );
        transport.expire();
        let mut events = Vec::new();
        let error = transport.poll(&mut events).unwrap_err();
        assert!(error.to_string().contains("did not complete"), "{error}");
        assert!(events.is_empty(), "{events:?}");
    }

    #[test]
    fn a_peer_rejects_a_header_from_another_layout() {
        let directory = directory("layout");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let (zero, peer) = connected();
        let peer = Peer {
            staged: staged(),
            directory,
            fingerprint: [3; 16],
            geometry: vec![geometry(64, &[("kv", 4096)], 4096)],
            link: Link::new(peer).unwrap(),
            _lock: lock,
        };
        let own = Header::new(
            &peer.geometry,
            [7; 32],
            [1; 16],
            key(128, 0x5a),
            None,
            [0; 16],
            2,
            UNIX_EPOCH + Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert!(peer.own(own).is_ok());
        let wider = vec![geometry(64, &[("kv", 8192)], 8192)];
        let foreign = Header::new(
            &wider,
            [7; 32],
            [1; 16],
            key(128, 0x5a),
            None,
            [0; 16],
            2,
            UNIX_EPOCH + Duration::from_secs(1_000_000),
        )
        .unwrap();
        assert!(peer.own(foreign).is_err());
        drop(zero);
    }

    #[test]
    fn a_peer_that_stops_reading_fails_the_job_instead_of_blocking() {
        let (zero, peer) = connected();
        let mut link = Link::new(zero).unwrap();
        // The peer never reads, so the socket buffer and then the queue fill.
        let frame = vec![0u8; 1 << 20];
        let started = Instant::now();
        let mut failure = None;
        for _ in 0..(BACKLOG * 4) {
            if let Err(error) = link.enqueue(&frame) {
                failure = Some(error);
                break;
            }
        }
        assert!(started.elapsed() < Duration::from_secs(5));
        let failure = failure.expect("the queue accepted more than its backlog");
        assert!(failure.to_string().contains("backlog"), "{failure}");
        drop(peer);
    }

    #[test]
    fn agreement_keeps_records_every_rank_holds_and_drops_their_orphans() {
        let (a, b, c, d) = (key(128, 1), key(256, 2), key(384, 3), key(128, 4));
        let zero = vec![
            scanned(a, None, true, 0),
            scanned(b, Some(a), true, 0),
            scanned(c, Some(b), true, 0),
            scanned(d, None, true, 0),
        ];
        // Rank one lacks b's row and holds no d; rank two lacks d's row too.
        let one = vec![
            scanned(a, None, true, 1),
            scanned(b, Some(a), false, 1),
            scanned(c, Some(b), true, 1),
        ];
        let two = vec![
            scanned(a, None, true, 2),
            scanned(b, Some(a), true, 2),
            scanned(c, Some(b), true, 2),
            scanned(d, None, false, 2),
        ];
        let peers = [one, two]
            .iter()
            .map(|records| decode_summary(&summary(records).unwrap()[5..]).unwrap())
            .collect::<Vec<_>>();
        let agreed = agree(&zero, &peers).unwrap();
        assert_eq!(agreed, HashMap::from([(a, true), (b, false), (c, true)]));
        let decoded = decode_agreed(&encode_agreed(&agreed)[5..]).unwrap();
        assert_eq!(decoded, agreed);

        // A peer whose header for `a` differs drops `a` and, with it, every descendant.
        let mut other = scanned(a, None, true, 1);
        other.header.bucket = [9; 16];
        let peers = [decode_summary(&summary(&[other]).unwrap()[5..]).unwrap()];
        assert!(agree(&zero, &peers).unwrap().is_empty());
    }

    #[test]
    fn agreement_compares_legacy_and_v3_headers_by_geometry() {
        for (version, replication) in [
            (1u32, record::Replication::default()),
            (2u32, record::Replication { pages: true, row: true }),
        ] {
            let mut compact = scanned(key(128, 1), None, true, 0);
            compact.header.set_replication(replication).unwrap();
            let mut bytes = compact.header.encode().unwrap();
            assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 3);
            bytes[8..12].copy_from_slice(&version.to_le_bytes());
            // This fixture has one rank and one plane. Legacy entries retain
            // an eight-byte plane size followed by the eight-byte row size.
            bytes[181..189].copy_from_slice(&compact.header.ranks[0].planes[0].to_le_bytes());
            bytes[189..197].copy_from_slice(&compact.header.ranks[0].row_bytes.to_le_bytes());
            bytes[197..].fill(0);
            let mut legacy = compact.clone();
            legacy.header = Header::decode(&bytes).unwrap();
            assert_eq!(legacy.header, compact.header);
            assert_eq!(legacy.header.encode().unwrap(), bytes);

            for (local, peer) in [(&compact, &legacy), (&legacy, &compact)] {
                let peers = [decode_summary(&summary(std::slice::from_ref(peer)).unwrap()[5..]).unwrap()];
                assert_eq!(
                    agree(std::slice::from_ref(local), &peers).unwrap(),
                    HashMap::from([(local.header.key, true)]),
                );
            }

            let mut different = legacy;
            different.header.ranks[0].row_bytes += 4096;
            let peers = [decode_summary(&summary(&[different]).unwrap()[5..]).unwrap()];
            assert!(agree(&[compact], &peers).unwrap().is_empty());
        }
    }

    #[test]
    fn events_and_peer_file_names_round_trip_and_reject_paths() {
        let event = TransportEvent::StoreInvalidated {
            id: JobId(11),
            error: invalid("partial store"),
        };
        let (kind, id, result) = Kind::of(&event);
        let frame = encode_event(kind, id, &result);
        let (kind, id, result) = decode_event(&frame[5..]).unwrap();
        assert!(matches!(
            kind.event(id, result),
            TransportEvent::StoreInvalidated { id: JobId(11), .. }
        ));
        for result in [
            Ok(42u64),
            Err(invalid("disk full")),
            Err(Error::caused_by(
                "rank 1: page checksum mismatch",
                invalid("page checksum mismatch").with_record_read(),
            )),
        ] {
            let frame = encode_event(Kind::Fetched, JobId(9), &result);
            let (kind, id, decoded) = decode_event(&frame[5..]).unwrap();
            assert_eq!((kind, id), (Kind::Fetched, JobId(9)));
            match (result, decoded) {
                (Ok(a), Ok(b)) => assert_eq!(a, b),
                (Err(a), Err(b)) => {
                    assert!(b.to_string().contains(&a.to_string()));
                    assert_eq!(a.is_record_read(), b.is_record_read());
                }
                other => panic!("{other:?}"),
            }
        }
        let directory = Path::new("/records");
        let key = key(4096, 0xab);
        let plain = record::file_name(&key);
        assert_eq!(file(directory, &plain).unwrap(), directory.join(&plain));
        let temporary = record::temporary_name(&key);
        assert_eq!(
            file(directory, &temporary).unwrap(),
            directory.join(&temporary)
        );
        for name in [
            "../etc/passwd",
            "/abs.ckpt",
            "x.ckpt",
            ".tmp",
            "",
            &format!("a/{plain}"),
        ] {
            assert!(file(directory, name).is_err(), "{name:?}");
        }
    }

#[test]
fn record_read_failure_survives_rank_events_and_aggregation() {
    let results = [
        Err(invalid("copy cancelled")),
        Err(invalid("page checksum mismatch").with_record_read()),
    ]
    .into_iter()
    .map(|result| {
        let frame = encode_event(Kind::Fetched, JobId(9), &result);
        let (kind, id, result) = decode_event(&frame[5..]).unwrap();
        assert_eq!((kind, id), (Kind::Fetched, JobId(9)));
        Some(result)
    })
    .collect();
    let mut transport = Sharded::new(staged(), Vec::new()).unwrap();
    transport.finish(
        JobId(9),
        Pending {
            kind: Kind::Fetched,
            results,
            invalidated: false,
            path: None,
            cleanup: None,
            header: None,
            started: Instant::now(),
        },
    );
    assert!(matches!(
        &transport.events[..],
        [TransportEvent::Fetched { id: JobId(9), result: Err(error) }]
            if error.is_record_read() && error.to_string().contains("rank 1: page checksum mismatch")
    ));
    transport.close().unwrap();
}

#[test]
fn space_pressure_survives_rank_events_and_aggregation() {
    for kind in [ErrorKind::StorageFull, ErrorKind::QuotaExceeded] {
        let frame = encode_event(
            Kind::Stored,
            JobId(7),
            &Err(Error::carrying(std::io::Error::from(kind))),
        );
        let (kind, id, result) = decode_event(&frame[5..]).unwrap();
        assert!(result.as_ref().unwrap_err().no_space());
        let mut transport = Sharded::new(staged(), Vec::new()).unwrap();
        transport.finish(
            id,
            Pending {
                kind,
                results: vec![Some(result)],
                invalidated: false,
                path: None,
                cleanup: None,
                header: None,
                started: Instant::now(),
            },
        );
        assert!(
            matches!(&transport.events[..], [TransportEvent::Stored { result: Err(error), .. }] if error.no_space())
        );
        transport.close().unwrap();
    }
}

#[cfg(unix)]
#[test]
fn wait_readable_wakes_promptly_on_incoming_frame() {
    let (a, b) = connected();
    let mut reader = Link::new(a).unwrap();
    let mut writer = Link::new(b).unwrap();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        writer.send(&Writer::new(CLOSE).finish()).unwrap();
        writer
    });
    let started = Instant::now();
    reader.wait_readable(Duration::from_millis(500));
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(100),
        "wait_readable took {elapsed:?} instead of waking on incoming data"
    );
    let _writer = sender.join().unwrap();
    assert_eq!(reader.receive().unwrap(), Some((CLOSE, Vec::new())));
}

#[cfg(unix)]
#[test]
fn wait_readable_waits_out_timeout_when_idle() {
    let (a, b) = connected();
    let mut reader = Link::new(a).unwrap();
    let mut writer = Link::new(b).unwrap();
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        writer.send(&Writer::new(CLOSE).finish()).unwrap();
        writer
    });
    let started = Instant::now();
    reader.wait_readable(Duration::from_millis(25));
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(15) && elapsed < Duration::from_millis(75),
        "wait_readable returned after {elapsed:?} instead of waiting out its 25 ms timeout"
    );
    assert_eq!(reader.receive().unwrap(), None);
    let _writer = sender.join().unwrap();
    assert_eq!(reader.receive().unwrap(), Some((CLOSE, Vec::new())));
}

#[test]
fn agree_prunes_page_only_leaves_after_row_intersection() {
    let dir = PathBuf::from("agree-test");
    let k1 = key(64, 1);
    let k2 = key(128, 2);
    let h1 = Header::new(
        &[geometry(64, &[("kv", 4096)], 4096)],
        [7; 32],
        [2; 16],
        k1,
        None,
        [0; 16],
        1,
        SystemTime::now(),
    )
    .unwrap();
    let h2 = Header::new(
        &[geometry(64, &[("kv", 4096)], 4096)],
        [7; 32],
        [2; 16],
        k2,
        Some(k1),
        [0; 16],
        1,
        SystemTime::now(),
    )
    .unwrap();
    let scanned = vec![
        Scanned {
            path: dir.join("1.ckpt"),
            header: h1.clone(),
            row: true,
            bytes: h1.length(true),
            modified: SystemTime::now(),
        },
        Scanned {
            path: dir.join("2.ckpt"),
            header: h2.clone(),
            row: true,
            bytes: h2.length(true),
            modified: SystemTime::now(),
        },
    ];
    let mut peer = HashMap::new();
    peer.insert(k1, (shape(&h1).unwrap(), true));
    // Peer lacks k2's row: intersecting drops k2's row, leaving k2 as a page-only leaf.
    peer.insert(k2, (shape(&h2).unwrap(), false));
    let agreed = agree(&scanned, &[peer]).unwrap();
    assert_eq!(agreed.get(&k1), Some(&true));
    assert!(!agreed.contains_key(&k2), "page-only leaf must be pruned");
}

fn insert_pending_store(
    transport: &mut Sharded,
    id: JobId,
    rank0: Result<u64>,
    path: PathBuf,
) {
    transport.pending.insert(
        (Kind::Stored, id),
        Pending {
            kind: Kind::Stored,
            results: vec![Some(rank0), None],
            invalidated: false,
            path: Some(path),
            cleanup: None,
            header: None,
            started: Instant::now(),
        },
    );
}

fn assert_invalidated(transport: &mut Sharded, expected_id: JobId) -> Error {
    match events(transport, 1).as_slice() {
        [TransportEvent::StoreInvalidated { id, error }] if *id == expected_id => {
            assert!(transport.pending.is_empty());
            error.clone()
        }
        other => panic!("expected StoreInvalidated for {expected_id:?}, got {other:?}"),
    }
}

#[test]
fn store_invalidated_matches_pending_store_and_propagates_across_ranks() {
    let dir = directory("store-invalidated");
    let fail_dir_sync = dir.join("fail-dir-sync");
    let (zero, peer) = connected();
    let mut peer = Link::new(peer).unwrap();
    let transfers = StoppedCopier::shared(&[geometry(64, &[("kv", 4096)], 4096)]).unwrap();
    let local = Staged::new(
        None,
        transfers,
        DiskThread::start_with_faults(
            "flare-shard-invalidated",
            crate::disk::Faults {
                fail_dir_sync: Some(fail_dir_sync.clone()),
                ..crate::disk::Faults::default()
            },
        )
        .unwrap(),
    );
    let mut transport = Sharded::new(local, vec![Link::new(zero).unwrap()]).unwrap();

    // Case 1: Peer sends `Kind::StoreInvalidated` over the wire while rank 0 failed pre-rename.
    // The pending `(Kind::Stored, id)` entry must match, complete, and surface `StoreInvalidated`.
    let first = record_file(&dir, 128);
    insert_pending_store(&mut transport, JobId(11), Err(invalid("pre-rename error")), first);
    peer.send(&encode_event(
        Kind::StoreInvalidated,
        JobId(11),
        &Err(invalid("dir sync failed")),
    ))
    .unwrap();
    let error = assert_invalidated(&mut transport, JobId(11));
    assert!(error.to_string().contains("pre-rename error"), "{error}");

    // Case 2: Peer sends `Kind::StoreInvalidated` while rank 0 wrote the record.
    // Rank 0 must clean up its file and surface `StoreInvalidated`.
    let second = record_file(&dir, 256);
    insert_pending_store(&mut transport, JobId(12), Ok(8192), second.clone());
    peer.send(&encode_event(
        Kind::StoreInvalidated,
        JobId(12),
        &Err(invalid("peer dir sync failed")),
    ))
    .unwrap();
    let error = assert_invalidated(&mut transport, JobId(12));
    assert!(
        error.to_string().contains("rank 1: peer dir sync failed"),
        "{error}"
    );
    assert!(!second.exists());

    // Case 3: Rank 0's local `Staged` emits `TransportEvent::StoreInvalidated` via fault injection
    // (`fail_dir_sync` on `store_empty`), and peer replies with a pre-rename failure.
    // `Sharded` must absorb rank 0's invalidation under `(Kind::Stored, id)` and emit
    // `StoreInvalidated` once the peer finishes.
    std::fs::write(&fail_dir_sync, b"fail").unwrap();
    let k3 = key(32, 0x33);
    let hdr = Header::new(
        &[geometry(64, &[("kv", 4096)], 4096)],
        [7; 32],
        [2; 16],
        k3,
        None,
        [0; 16],
        0,
        SystemTime::now(),
    )
    .unwrap();
    let tmp = dir.join(record::temporary_name(&k3));
    let final_path = dir.join(record::file_name(&k3));
    transport
        .store_empty(JobId(13), hdr, tmp, final_path)
        .unwrap();
    assert_eq!(reply(&mut peer).0, STORE_EMPTY);
    peer.send(&encode_event(
        Kind::Stored,
        JobId(13),
        &Err(invalid("peer write failed")),
    ))
    .unwrap();
    let error = assert_invalidated(&mut transport, JobId(13));
    assert!(
        error.to_string().contains("rank 0:") || error.to_string().contains("rank 1:"),
        "{error}"
    );

    drop(peer);
    let _ = transport.close();
    std::fs::remove_dir_all(dir).unwrap();
}
