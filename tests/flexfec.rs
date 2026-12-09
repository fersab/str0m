//! FlexFEC (RFC 8627): negotiation, and lost packets rebuilt from repair packets instead of
//! resent.

use std::net::Ipv4Addr;
use std::time::{Duration, Instant};

use netem::{NetemConfig, Probability, RandomLoss};
use str0m::format::Codec;
use str0m::media::{Direction, MediaKind, Mid, Pt};
use str0m::rtp::rtcp::Rtcp;
use str0m::rtp::{RawPacket, RtpWrite};
use str0m::{Candidate, Event, Rtc, RtcError};
use tracing::info_span;

mod common;
use common::{Peer, TestRtc, init_crypto_default, init_log, progress, vp8_data};

/// The payload type str0m gives FlexFEC by default.
const FLEXFEC_PT: u8 = 116;

/// What the receiver saw of a VP8 stream sent over a lossy link.
#[derive(Debug)]
struct Outcome {
    /// Whether the m-line negotiated FlexFEC.
    negotiated: bool,
    /// Repair packets that arrived.
    repairs: usize,
    /// Packets the receiver asked for again.
    nacked: usize,
    /// Frames handed on: their RTP time and data.
    frames: Vec<(u64, Vec<u8>)>,
}

/// L (RTP mode, FlexFEC offered) connected to R (frame mode) over a send-only video m-line.
struct Pair {
    l: TestRtc,
    r: TestRtc,
    mid: Mid,
    /// Whether the m-line negotiated FlexFEC.
    negotiated: bool,
    /// When both were connected.
    start: Instant,
}

/// Connects L and R; `receiver_fec` enables FlexFEC on R.
fn connect(receiver_fec: bool) -> Result<Pair, RtcError> {
    init_log();
    init_crypto_default();
    let now = Instant::now();
    let builder = |peer: Peer| {
        let builder = Rtc::builder().enable_raw_packets(true);
        match peer.crypto_provider() {
            Some(crypto) => builder.set_crypto_provider(crypto),
            None => builder,
        }
    };
    let rtc_l = builder(Peer::Left).set_rtp_mode(true).enable_flexfec(true);
    let rtc_r = builder(Peer::Right)
        .set_reordering_size_video(5)
        .enable_flexfec(receiver_fec);
    let mut l = TestRtc::new_with_rtc(info_span!("L"), rtc_l.build(now));
    let mut r = TestRtc::new_with_rtc(info_span!("R"), rtc_r.build(now));
    l.add_local_candidate(Candidate::host(
        (Ipv4Addr::new(1, 1, 1, 1), 1000).into(),
        "udp",
    )?);
    r.add_local_candidate(Candidate::host(
        (Ipv4Addr::new(2, 2, 2, 2), 2000).into(),
        "udp",
    )?);

    let mut change = l.sdp_api();
    let mid = change.add_media(MediaKind::Video, Direction::SendOnly, None, None, None);
    let (offer, pending) = change.apply().unwrap();
    let answer = r.rtc.sdp_api().accept_offer(offer)?;
    let negotiated = answer.to_sdp_string().contains("flexfec/90000");
    l.rtc.sdp_api().accept_answer(pending, answer)?;
    while !l.is_connected() && !r.is_connected() {
        progress(&mut l, &mut r)?;
    }
    let start = l.last.max(r.last);
    l.last = start;
    r.last = start;
    Ok(Pair {
        l,
        r,
        mid,
        negotiated,
        start,
    })
}

/// Sends the VP8 test stream from L to R on `pt` (VP8's by default) for about 5 s, with `loss`
/// towards R and FlexFEC repair packets at `rate` where negotiated.
fn send_vp8(pair: &mut Pair, pt: Option<Pt>, rate: f32, loss: f32) -> Result<(), RtcError> {
    let Pair {
        l,
        r,
        mid,
        start: max,
        ..
    } = pair;
    let (mid, max) = (*mid, *max);
    assert_eq!(l.params_vp8().spec().codec, Codec::Vp8);
    let pt = pt.unwrap_or(l.params_vp8().pt());
    l.direct_api()
        .stream_tx_by_mid(mid, None)
        .unwrap()
        .set_fec_rate(rate);
    if loss > 0.0 {
        let loss = RandomLoss::new(Probability::new(loss));
        r.set_netem(NetemConfig::new().loss(loss).seed(7));
    }

    for (relative, header, payload) in vp8_data() {
        while (l.last - max) < relative {
            progress(l, r)?;
        }
        let mut direct = l.direct_api();
        let tx = direct.stream_tx_by_mid(mid, None).unwrap();
        tx.write_rtp(
            RtpWrite::new(
                pt,
                header.sequence_number(None),
                header.timestamp,
                max + relative,
                payload,
            )
            .marker(header.marker)
            .nackable(true),
        );
        progress(l, r)?;
        if l.duration() > Duration::from_secs(5) {
            break;
        }
    }
    let settle = l.duration() + Duration::from_secs(1);
    while l.duration() < settle {
        progress(l, r)?;
    }
    Ok(())
}

/// Sends the VP8 test stream with `loss` towards R. `receiver_fec` enables FlexFEC on R (L
/// always offers it, with `rate`).
fn run(receiver_fec: bool, rate: f32, loss: f32) -> Result<Outcome, RtcError> {
    let mut pair = connect(receiver_fec)?;
    send_vp8(&mut pair, None, rate, loss)?;
    let mut outcome = Outcome {
        negotiated: pair.negotiated,
        repairs: 0,
        nacked: 0,
        frames: vec![],
    };
    for (_, event) in &pair.r.events {
        match event {
            Event::MediaData(data) => outcome.frames.push((data.time.numer(), data.data.to_vec())),
            e => match e.as_raw_packet() {
                Some(RawPacket::RtpRx(h, _)) if *h.payload_type == FLEXFEC_PT => {
                    outcome.repairs += 1
                }
                Some(RawPacket::RtcpTx(Rtcp::Nack(n))) => {
                    outcome.nacked += n
                        .reports
                        .iter()
                        .map(|e| e.into_iter(0.into()).count())
                        .sum::<usize>()
                }
                _ => {}
            },
        }
    }
    Ok(outcome)
}

#[test]
pub fn flexfec_needs_both_sides() -> Result<(), RtcError> {
    let outcome = run(false, 0.5, 0.1)?;
    assert!(!outcome.negotiated, "{outcome:?}");
    assert_eq!(
        outcome.repairs, 0,
        "no repair packets without FlexFEC: {outcome:?}"
    );
    Ok(())
}

#[test]
pub fn flexfec_rebuilds_lost_packets_instead_of_resends() -> Result<(), RtcError> {
    let without = run(false, 0.5, 0.1)?;
    let with = run(true, 0.5, 0.1)?;
    let summary = |o: &Outcome| (o.repairs, o.nacked, o.frames.len());
    let (with_s, without_s) = (summary(&with), summary(&without));
    assert!(with.negotiated);
    assert!(with.repairs > 0, "repair packets arrive: {with_s:?}");
    assert!(
        with.nacked * 2 < without.nacked,
        "far fewer packets asked for again (repairs, nacked, frames): {with_s:?} against {without_s:?}"
    );
    assert!(
        with.frames.len() >= without.frames.len(),
        "{with_s:?} against {without_s:?}"
    );
    Ok(())
}

#[test]
pub fn flexfec_rebuilt_frames_are_byte_for_byte_the_sent_ones() -> Result<(), RtcError> {
    let clean = run(true, 0.5, 0.0)?;
    let lossy = run(true, 0.5, 0.1)?;
    assert!(lossy.repairs > 0 && !clean.frames.is_empty());
    // Nothing was asked for again: every lost packet was rebuilt from repair packets.
    assert_eq!(lossy.nacked, 0);
    assert_eq!(lossy.frames.len(), clean.frames.len());
    for (lossy, clean) in lossy.frames.iter().zip(&clean.frames) {
        assert!(lossy == clean, "frame at {} differs", clean.0);
    }
    Ok(())
}

#[test]
pub fn flexfec_payload_type_without_a_protected_stream_is_dropped() -> Result<(), RtcError> {
    // Media on FlexFEC's payload type, no CSRC: not a repair packet, and never media.
    let mut pair = connect(true)?;
    assert!(pair.negotiated);
    send_vp8(&mut pair, Some(FLEXFEC_PT.into()), 0.0, 0.0)?;
    let frames = pair
        .r
        .events
        .iter()
        .filter(|(_, e)| matches!(e, Event::MediaData(_)))
        .count();
    assert_eq!(frames, 0);
    Ok(())
}
