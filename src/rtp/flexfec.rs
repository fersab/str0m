//! FlexFEC (RFC 8627): repair packets that let a receiver rebuild a lost RTP packet without a
//! resend.
//!
//! Only the flexible-mask variant (R = 0, F = 0) protecting a single stream is produced and
//! understood: the repair packet's CSRC names the protected stream, and its FEC header carries one
//! sequence number base and one mask. The mask's k-bits are read as libWebRTC does: a k-bit of 1
//! marks the last part of the mask.
//!
//! The sender protects each frame (at most [`MAX_PROTECTED`] packets at a time) with a number of
//! repair packets set by a rate. Packet `i` of a frame goes into group `i % groups`, so a burst of
//! consecutive losses spreads over different groups, and each group's repair packet can rebuild one
//! lost packet of its group.

use std::collections::BTreeMap;

use super::SeqNo;

/// The most packets one repair packet can protect: the longest mask (RFC 8627 §4.2.2.1).
const MAX_PROTECTED: usize = 110;

/// The fixed part of an RTP header (no CSRC list, no extensions).
const RTP_FIXED_HEADER: usize = 12;

/// The FEC header's recovery fields, and the start of a protected packet's bit string: the RTP
/// header's first two bytes, the packet's length after the fixed header, and the timestamp.
const RECOVERY_LEN: usize = 8;

/// The longest RTP packet a repair can rebuild: bounds what a malformed repair can make us
/// allocate.
const MAX_PACKET: usize = 2048;

/// How many sequence numbers back received packets are kept for rebuilding: a frame's repair
/// packets follow its last packet, and a frame has at most a few hundred packets.
const KEEP_BEHIND: u64 = 512;

/// How many repair packets may wait for the rest of their group.
const MAX_PENDING: usize = 64;

/// A protected packet as the FEC XOR sees it (RFC 8627 §6.2): the RTP header's first two bytes,
/// the length after the fixed header (16 bits), the timestamp, then every byte after the fixed
/// header (CSRCs, extensions, payload, padding). The sequence number and SSRC are not covered.
fn bit_string(packet: &[u8]) -> Option<Vec<u8>> {
    bit_string_of(packet, &[])
}

/// [`bit_string`] of the packet `header` followed by `payload`.
fn bit_string_of(header: &[u8], payload: &[u8]) -> Option<Vec<u8>> {
    let total = header.len() + payload.len();
    if header.len() < RTP_FIXED_HEADER || total > MAX_PACKET {
        return None;
    }
    let len = (total - RTP_FIXED_HEADER) as u16;
    let mut bits = Vec::with_capacity(RECOVERY_LEN + total - RTP_FIXED_HEADER);
    bits.extend_from_slice(&header[0..2]);
    bits.extend_from_slice(&len.to_be_bytes());
    bits.extend_from_slice(&header[4..8]);
    bits.extend_from_slice(&header[RTP_FIXED_HEADER..]);
    bits.extend_from_slice(payload);
    Some(bits)
}

/// XORs `bits` into `acc`, growing `acc` with zeros to the longer of the two.
fn xor_into(acc: &mut Vec<u8>, bits: &[u8]) {
    if acc.len() < bits.len() {
        acc.resize(bits.len(), 0);
    }
    for (a, b) in acc.iter_mut().zip(bits) {
        *a ^= b;
    }
}

/// Where mask index `i` sits among the mask's 112 bits (k-bits at 0 and 16).
fn mask_bit(i: usize) -> usize {
    match i {
        0..=14 => 1 + i,
        15..=45 => 17 + (i - 15),
        _ => 48 + (i - 46),
    }
}

/// Appends the sequence number base and the mask of `indices` (each below [`MAX_PROTECTED`],
/// relative to `base`): 15, 46 or 110 bits, the shortest that holds them.
fn write_mask(out: &mut Vec<u8>, base: u16, indices: &[usize]) {
    let mut mask = [0_u8; 14];
    let mut set = |pos: usize| mask[pos / 8] |= 0x80 >> (pos % 8);
    for &i in indices {
        set(mask_bit(i));
    }
    let highest = indices.iter().copied().max().unwrap_or(0);
    let len = if highest < 15 {
        set(0);
        2
    } else if highest < 46 {
        set(16);
        6
    } else {
        14
    };
    out.extend_from_slice(&base.to_be_bytes());
    out.extend_from_slice(&mask[..len]);
}

/// Reads a sequence number base and a mask: the base, the protected indices relative to it, and
/// the bytes used. None if `data` is too short.
fn read_mask(data: &[u8]) -> Option<(u16, Vec<usize>, usize)> {
    let base = u16::from_be_bytes([*data.first()?, *data.get(1)?]);
    let mask = data.get(2..)?;
    let len = if *mask.first()? & 0x80 != 0 {
        2
    } else if *mask.get(2)? & 0x80 != 0 {
        6
    } else {
        14
    };
    let mask = mask.get(..len)?;
    let indices = (0..MAX_PROTECTED)
        .filter(|&i| mask_bit(i) < len * 8)
        .filter(|&i| mask[mask_bit(i) / 8] & (0x80 >> (mask_bit(i) % 8)) != 0)
        .collect();
    Some((base, indices, 2 + len))
}

/// Builds repair payloads (FEC header and repair data) for the packets of one frame on the sending
/// side, as they are sent.
#[derive(Debug, Default)]
pub(crate) struct FecEncoder {
    /// The frame's packets so far: sequence number and bit string.
    block: Vec<(u16, Vec<u8>)>,
}

impl FecEncoder {
    /// Adds a sent media packet (the plaintext RTP packet). When it ends the frame, or the block
    /// is full, returns the block's repair payloads: `ceil(packets * rate)` of them, at least one,
    /// at most one per packet. A rate of zero or less sends none and forgets the block.
    pub fn push(&mut self, seq: u16, packet: &[u8], end_of_frame: bool, rate: f32) -> Vec<Vec<u8>> {
        let Some(bits) = bit_string(packet) else {
            return vec![];
        };
        let base = self.block.first().map(|(s, _)| *s);
        let fits = base.is_none_or(|base| (seq.wrapping_sub(base) as usize) < MAX_PROTECTED);
        let mut repairs = vec![];
        if !fits {
            repairs = self.finish(rate);
        }
        self.block.push((seq, bits));
        if end_of_frame || self.block.len() == MAX_PROTECTED {
            repairs.extend(self.finish(rate));
        }
        repairs
    }

    /// The repair payloads for the packets so far, and an empty block.
    fn finish(&mut self, rate: f32) -> Vec<Vec<u8>> {
        let block = std::mem::take(&mut self.block);
        if block.is_empty() || rate.is_nan() || rate <= 0.0 {
            return vec![];
        }
        let groups = ((block.len() as f32 * rate.min(1.0)).ceil() as usize).clamp(1, block.len());
        let base = block[0].0;
        (0..groups)
            .map(|group| {
                let members = block.iter().skip(group).step_by(groups);
                let mut acc = Vec::new();
                let mut indices = Vec::new();
                for (seq, bits) in members {
                    xor_into(&mut acc, bits);
                    indices.push(seq.wrapping_sub(base) as usize);
                }
                repair_payload(&acc, base, &indices)
            })
            .collect()
    }
}

/// A repair payload: the FEC header (R = 0, F = 0, recovery fields, base and mask) followed by the
/// XOR of the protected packets after their recovery fields.
fn repair_payload(acc: &[u8], base: u16, indices: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(acc.len() + 16);
    out.push(acc[0] & 0x3f);
    out.extend_from_slice(&acc[1..RECOVERY_LEN]);
    write_mask(&mut out, base, indices);
    out.extend_from_slice(&acc[RECOVERY_LEN..]);
    out
}

/// A received repair packet still waiting for enough of its group.
#[derive(Debug)]
struct Repair {
    /// The FEC header's recovery fields.
    recovery: [u8; RECOVERY_LEN],
    /// The protected packets, in order.
    protected: Vec<SeqNo>,
    /// The repair data after the FEC header.
    data: Vec<u8>,
}

/// Rebuilds lost packets of one protected stream on the receiving side, from the packets that
/// arrived and the repair packets.
#[derive(Debug, Default)]
pub(crate) struct FecDecoder {
    /// Recently received or rebuilt protected packets: bit strings by sequence number.
    recent: BTreeMap<SeqNo, Vec<u8>>,
    /// Repair packets that may still rebuild a packet.
    pending: Vec<Repair>,
}

/// A rebuilt RTP packet (plaintext) and its sequence number.
pub(crate) type Rebuilt = (SeqNo, Vec<u8>);

/// What to do with a waiting repair packet.
enum Verdict {
    /// Its whole group is here: it has nothing left to rebuild.
    Done,
    /// It rebuilds the one packet its group lacks: the packet, and its bit string to keep.
    Rebuilt(Rebuilt, Vec<u8>),
    /// More than one of its packets are missing: it waits.
    Wait,
}

impl FecDecoder {
    /// Notes a protected packet as received on the wire, its RTP header bytes and plaintext payload
    /// as they came (not a resend: a resend's header extensions differ from the original's).
    /// Returns the packets this lets a waiting repair packet rebuild, for the stream `ssrc`.
    pub fn on_media(
        &mut self,
        seq: SeqNo,
        (header, payload): (&[u8], &[u8]),
        ssrc: u32,
    ) -> Vec<Rebuilt> {
        let Some(bits) = bit_string_of(header, payload) else {
            return vec![];
        };
        self.recent.insert(seq, bits);
        self.forget_old(seq);
        let rebuilt = self.settle_covering(seq, ssrc);
        self.forget_behind_newest();
        rebuilt
    }

    /// Notes that `seq` came as a resend: a repair packet covering it can no longer rebuild
    /// anything, since the original's bytes are not known.
    pub fn on_resend(&mut self, seq: SeqNo) {
        self.pending
            .retain(|r| r.protected.binary_search(&seq).is_err());
    }

    /// Takes a repair packet's payload for the stream `ssrc`; `extend` turns its 16-bit base into
    /// the stream's extended sequence number. Returns the packets it lets us rebuild.
    pub fn on_repair(
        &mut self,
        payload: &[u8],
        ssrc: u32,
        extend: impl Fn(u16) -> SeqNo,
    ) -> Vec<Rebuilt> {
        let Some(repair) = parse_repair(payload, extend) else {
            return vec![];
        };
        let mut rebuilt = vec![];
        match self.verdict(&repair, ssrc) {
            Verdict::Done => {}
            Verdict::Wait => {
                if self.pending.len() == MAX_PENDING {
                    self.pending.remove(0);
                }
                self.pending.push(repair);
            }
            Verdict::Rebuilt((seq, packet), bits) => {
                self.recent.insert(seq, bits);
                rebuilt.push((seq, packet));
                rebuilt.extend(self.settle_covering(seq, ssrc));
                self.forget_behind_newest();
            }
        }
        rebuilt
    }

    /// Settles the waiting repair packets covering `seq`, which just came or was rebuilt, and in
    /// turn those covering what they rebuild.
    fn settle_covering(&mut self, seq: SeqNo, ssrc: u32) -> Vec<Rebuilt> {
        let mut rebuilt = vec![];
        let mut todo = vec![seq];
        while let Some(seq) = todo.pop() {
            let mut i = 0;
            while i < self.pending.len() {
                if self.pending[i].protected.binary_search(&seq).is_err() {
                    i += 1;
                    continue;
                }
                match self.verdict(&self.pending[i], ssrc) {
                    Verdict::Wait => i += 1,
                    Verdict::Done => {
                        self.pending.remove(i);
                    }
                    Verdict::Rebuilt((seq, packet), bits) => {
                        self.pending.remove(i);
                        self.recent.insert(seq, bits);
                        todo.push(seq);
                        rebuilt.push((seq, packet));
                    }
                }
            }
        }
        rebuilt
    }

    /// What `repair` can do now.
    fn verdict(&self, repair: &Repair, ssrc: u32) -> Verdict {
        let mut missing = repair
            .protected
            .iter()
            .filter(|s| !self.recent.contains_key(s));
        let seq = match (missing.next(), missing.next()) {
            (None, _) => return Verdict::Done,
            (Some(&seq), None) => seq,
            (Some(_), Some(_)) => return Verdict::Wait,
        };
        let Some((bits, packet)) = self.rebuild_one(repair, seq, ssrc) else {
            // A repair that does not add up (or is out of bounds) rebuilds nothing.
            return Verdict::Done;
        };
        Verdict::Rebuilt((seq, packet), bits)
    }

    /// The bit string and RTP packet of `seq`, the one packet of `repair`'s group not received.
    fn rebuild_one(&self, repair: &Repair, seq: SeqNo, ssrc: u32) -> Option<(Vec<u8>, Vec<u8>)> {
        let mut acc = repair.recovery.to_vec();
        acc.extend_from_slice(&repair.data);
        for s in repair.protected.iter().filter(|s| **s != seq) {
            xor_into(&mut acc, self.recent.get(s)?);
        }
        let len = u16::from_be_bytes([acc[2], acc[3]]) as usize;
        if RECOVERY_LEN + len > acc.len() || RTP_FIXED_HEADER + len > MAX_PACKET {
            return None;
        }
        let mut packet = Vec::with_capacity(RTP_FIXED_HEADER + len);
        packet.push(0x80 | (acc[0] & 0x3f));
        packet.push(acc[1]);
        packet.extend_from_slice(&(*seq as u16).to_be_bytes());
        packet.extend_from_slice(&acc[4..8]);
        packet.extend_from_slice(&ssrc.to_be_bytes());
        packet.extend_from_slice(&acc[RECOVERY_LEN..RECOVERY_LEN + len]);
        let bits = bit_string(&packet)?;
        Some((bits, packet))
    }

    /// [`Self::forget_old`] behind the newest packet kept: rebuilt packets count too, so repair
    /// packets alone cannot make the decoder keep more than [`KEEP_BEHIND`] packets.
    fn forget_behind_newest(&mut self) {
        if let Some(&newest) = self.recent.keys().next_back() {
            self.forget_old(newest);
        }
    }

    /// Drops received packets and repair packets too far behind `newest` to matter.
    fn forget_old(&mut self, newest: SeqNo) {
        let horizon: SeqNo = (*newest).saturating_sub(KEEP_BEHIND).into();
        while let Some(entry) = self.recent.first_entry() {
            if *entry.key() >= horizon {
                break;
            }
            entry.remove();
        }
        self.pending
            .retain(|r| r.protected.last().is_some_and(|last| *last >= horizon));
    }
}

/// A repair packet's FEC header and data, or None if it is not a single-stream flexible-mask
/// repair packet (R = 1 retransmissions and F = 1 fixed row/column masks are not used here).
fn parse_repair(payload: &[u8], extend: impl Fn(u16) -> SeqNo) -> Option<Repair> {
    let recovery: [u8; RECOVERY_LEN] = payload.get(..RECOVERY_LEN)?.try_into().ok()?;
    if recovery[0] & 0xc0 != 0 {
        return None;
    }
    let (base, indices, used) = read_mask(&payload[RECOVERY_LEN..])?;
    if indices.is_empty() {
        return None;
    }
    let base = extend(base);
    let protected = indices
        .iter()
        .map(|i| SeqNo::from(*base + *i as u64))
        .collect();
    Some(Repair {
        recovery,
        protected,
        data: payload[RECOVERY_LEN + used..].to_vec(),
    })
}

#[cfg(test)]
mod test {
    use super::*;

    const SSRC: u32 = 0x1234_5678;

    /// An RTP packet with a one-byte header extension, `len` payload bytes and the marker on the
    /// frame's last packet.
    fn packet(seq: u16, len: usize, marker: bool) -> Vec<u8> {
        let mut p = vec![0x90, 96 | if marker { 0x80 } else { 0 }];
        p.extend_from_slice(&seq.to_be_bytes());
        p.extend_from_slice(&(90_000_u32 + seq as u32 * 3000).to_be_bytes());
        p.extend_from_slice(&SSRC.to_be_bytes());
        p.extend_from_slice(&[0xbe, 0xde, 0, 1, 0x10, seq as u8, 0, 0]);
        p.extend((0..len).map(|i| (i as u8) ^ (seq as u8)));
        p
    }

    /// A frame of `n` packets from `first`, of uneven sizes, and its repair payloads at `rate`.
    fn frame(first: u16, n: usize, rate: f32) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let mut encoder = FecEncoder::default();
        let mut repairs = vec![];
        let packets: Vec<_> = (0..n)
            .map(|i| {
                packet(
                    first.wrapping_add(i as u16),
                    900 + (i * 37) % 300,
                    i + 1 == n,
                )
            })
            .collect();
        for (i, p) in packets.iter().enumerate() {
            let seq = first.wrapping_add(i as u16);
            repairs.extend(encoder.push(seq, p, i + 1 == n, rate));
        }
        (packets, repairs)
    }

    fn extend(seq: u16) -> SeqNo {
        SeqNo::from(seq as u64)
    }

    /// A test packet as the receive path hands it over: header (with its extension) and payload.
    fn split(packet: &[u8]) -> (&[u8], &[u8]) {
        packet.split_at(20)
    }

    #[test]
    fn repairs_alone_keep_memory_bounded() {
        let mut decoder = FecDecoder::default();
        for seq in 0..5000u16 {
            // One packet, one repair packet protecting it: rebuilt from the repair alone.
            let (_, repairs) = frame(seq, 1, 1.0);
            assert_eq!(decoder.on_repair(&repairs[0], SSRC, extend).len(), 1);
        }
        assert!(decoder.recent.len() as u64 <= KEEP_BEHIND + 1);
    }

    #[test]
    fn a_resend_retires_the_repairs_it_belongs_to() {
        let (packets, repairs) = frame(7, 6, 0.1);
        let mut decoder = FecDecoder::default();
        for (i, p) in packets.iter().enumerate().skip(2) {
            decoder.on_media(SeqNo::from(7 + i as u64), split(p), SSRC);
        }
        assert!(decoder.on_repair(&repairs[0], SSRC, extend).is_empty());
        assert_eq!(decoder.pending.len(), 1);
        decoder.on_resend(SeqNo::from(7));
        assert!(decoder.pending.is_empty());
    }

    #[test]
    fn one_lost_packet_per_group_comes_back_byte_for_byte() {
        for n in [1, 5, 14, 15, 16, 45, 46, 47, 109, 110] {
            let (packets, repairs) = frame(1000, n, 0.25);
            let groups = repairs.len();
            assert_eq!(groups, (n as f32 * 0.25).ceil() as usize);
            // Lose the first packet of every group.
            let lost: Vec<usize> = (0..groups).collect();
            let mut decoder = FecDecoder::default();
            let mut rebuilt = vec![];
            for (i, p) in packets.iter().enumerate() {
                if !lost.contains(&i) {
                    rebuilt.extend(decoder.on_media(SeqNo::from(1000 + i as u64), split(p), SSRC));
                }
            }
            for r in &repairs {
                rebuilt.extend(decoder.on_repair(r, SSRC, extend));
            }
            rebuilt.sort();
            assert_eq!(rebuilt.len(), lost.len(), "{n} packets");
            for (seq, bytes) in rebuilt {
                assert_eq!(bytes, packets[*seq as usize - 1000], "packet {seq} of {n}");
            }
        }
    }

    #[test]
    fn two_lost_in_one_group_wait_for_one_of_them() {
        let (packets, repairs) = frame(7, 6, 0.1);
        assert_eq!(repairs.len(), 1);
        let mut decoder = FecDecoder::default();
        for (i, p) in packets.iter().enumerate().skip(2) {
            assert!(
                decoder
                    .on_media(SeqNo::from(7 + i as u64), split(p), SSRC)
                    .is_empty()
            );
        }
        assert!(decoder.on_repair(&repairs[0], SSRC, extend).is_empty());
        let rebuilt = decoder.on_media(SeqNo::from(7), split(&packets[0]), SSRC);
        assert_eq!(rebuilt, vec![(SeqNo::from(8), packets[1].clone())]);
    }

    #[test]
    fn a_repair_before_its_packets_rebuilds_when_they_come() {
        let (packets, repairs) = frame(65_530, 10, 0.1);
        let mut decoder = FecDecoder::default();
        // Sequence numbers roll over inside the frame; extend them past 65535.
        let ext = |s: u16| SeqNo::from(if s < 100 { 65_536 + s as u64 } else { s as u64 });
        assert!(decoder.on_repair(&repairs[0], SSRC, ext).is_empty());
        let mut rebuilt = vec![];
        for (i, p) in packets.iter().enumerate().take(9) {
            let seq = ext(65_530_u16.wrapping_add(i as u16));
            rebuilt.extend(decoder.on_media(seq, split(p), SSRC));
        }
        assert_eq!(
            rebuilt,
            vec![(ext(65_530_u16.wrapping_add(9)), packets[9].clone())]
        );
    }

    #[test]
    fn no_rate_sends_no_repairs() {
        let (_, repairs) = frame(1, 10, 0.0);
        assert!(repairs.is_empty());
    }

    #[test]
    fn masks_round_trip_in_all_three_sizes() {
        for indices in [vec![0, 14], vec![0, 15, 45], vec![1, 46, 109], vec![109]] {
            let mut out = vec![];
            write_mask(&mut out, 4242, &indices);
            let expected_len = match indices.iter().max().unwrap() {
                0..=14 => 4,
                15..=45 => 8,
                _ => 16,
            };
            assert_eq!(out.len(), expected_len);
            assert_eq!(read_mask(&out), Some((4242, indices, expected_len)));
        }
    }

    #[test]
    fn broken_repairs_rebuild_nothing() {
        let (packets, repairs) = frame(1, 4, 1.0);
        let mut decoder = FecDecoder::default();
        for (i, p) in packets.iter().enumerate().skip(1) {
            decoder.on_media(SeqNo::from(1 + i as u64), split(p), SSRC);
        }
        let mut retransmission = repairs[0].clone();
        retransmission[0] |= 0x80;
        for bad in [&[][..], &repairs[0][..9], &retransmission[..]] {
            assert!(decoder.on_repair(bad, SSRC, extend).is_empty());
        }
        let mut too_long = repairs[0].clone();
        too_long[2] = 0xff;
        too_long[3] = 0xff;
        assert!(decoder.on_repair(&too_long, SSRC, extend).is_empty());
    }
}
