use std::sync::OnceLock;

const LETTER_VLQ: &str = concat!(
    "_2I6Im10:0405F1N1g>4;>47010_441123106012101C1p21h48c51c1206f1e2J43k1h1a111`310?171:220@01MMv2;0H^191",
    "405E409030GH7:5G15Ag1x1s130B079??47212E16103330@0=112>1:085412E16111111O310C2@8121E16111430B0?1G0;72",
    "12E16111430N112?0A015321331101131323;F0r17121F1?30J22021N047121F191430O111?1A8121f120@05282H55A3G181",
    "026x1m111<6x1110141G101911902410E3^10}171a1K4q3h1D0@5433031724<<0Ac110502h11j:132610132f1132^1132610",
    "132>1v1132`2c1?@s2253iC2@1I5h2677A=B>A><12?q1a1040a2v2742_1105c2:No1M24;i14It1F9r1p20{2l1A7t1M=1:i1J",
    "a1g12:a12:5h122g131511305}5^2s8252c125271010101N2r11610321633254<5216r30=0@<c3040291034601010131:235",
    "440r11yq2b76331<c110502u170@F9616161616161616n20s>1h14514s2621w2135h11{2AOn1?^@}k6^2jrEa2k12j83?:1Dl",
    "1@N2c2o182d32`2211017E?12131FMq1>o1|153011;K:FIL7l1L0@419:41f1G217DF303o11031242010H22:72<5252596161",
    "h11=6p3Ma{:<F4n1bf8k;2g3d16<450191<141011111i3_1h;B}12s1f1;r341d4b1I6I;v235252522a1;1I1B111>2=`1x3c<",
    "L3n1m1O=C176c1:M2a147n1{4Ba14a14e18q1<:1>16111:1>16113q1<t99E:7H51g118c25201i111302F:F9N_2B11:E:Id2u",
    "161^20?3121Lh1L3La171KKs1:E:B=Al3f2u1p1=p1=a1d1K9Fx7g161@2y1L:08Eh1Al1DKF<r1w1120=j1^1HJa1M0208`130<",
    "m1>3E010a1A1HC1}1610131>197l1d17212E16111430B0<4N910201c110I010j1r1B3D2Nm1D110v5l1g13b1m1D0y1h1=0e2J",
    "c16w5i1r3}1O72027111G?010|272d1@010L0:e170E0;k1C0Bf2e6^1O81b1A0o1Mn36111c1E0I5111O>0e:B?01<1_1z30m2w",
    "Ld7a6jp2^3?m_1A5Ixz35dBws6M`u1vA7NAl2AMBm1@3OD5Bn=j1q6}1^4h250`2<^2110Lu}58sd1g19eu8316111`9?0M220>3",
    "8i<bf2h35<3879dy5r21d2112021231;10161^21327161K131410361q:2H1H1N1H1N1H1N1H1N1H17rw1N65c8{1p4j1:6@0_:",
    "MBi1b?Kb7M20m?613111>1b6y1a270rc131J1110201913101060401010121110201010101011102316131310191@52141@bh",
    "4}tg1^1w_46{62_r5>ng7?kC`k2{@`m1hx45}`4",
);

const MARK_VLQ: &str = concat!(
    "^Hm3q86e8j110111110f2:n1D@0c36252113a10NJy2:x1890H3181214i12y18h1G1^1t121A16:1M2v1016212290:1J022v10",
    "14412230N130;2v10171212D1F512v1016212272:1N0y14321390f14u1016121371;1M2v1016121371;1?0<3u1116121390:",
    "1M2d20451017B1{1026<7`3028;6g21K0101041o1C115:1a190b3CG342122633=;10:3}E2pM3L2M1N1^2O90k1210s31`10t3",
    ";4;y64w191L20n1No14m1@d18<2N<v1=n1Cv421D406022d6}1nF^1|}22k40^3OhA5g31rlM319^11n21n803040G440q21p1AJ",
    "A=0d17I<j13m1=b10a2=<081k12p1012215110g1451j7711nwC0_G?@?kN0`70s44dr121153f1240c51{A3_24{91m23d2:o13",
    "x32s1>g1021:3k1:70{12b1=@1j10<2n1=8311z2;6020{4;E3u1116212290:12634a281020131410>1p2AG0o2Ci7628K1p2@",
    "h3<c3>^8>s7511231011k462630L9f1613809:l1?s<717p2E1=x3530111610`241114y:39110n1634G0ce506>fd;A^l24y16",
    "v^101t173o20;1icC1_q4k12F|@4358726N3r42y{1t14o180>0F41>nh161@261114b30^56u;0{13z?3|71^G6k36s{cHm7",
);

const NUMBER_VLQ: &str = concat!(
    "n19v315022_k19d49d69z<9t3945j39t39t3925l3<q3986e39f367Bk39^39t39d2Cj89d29mFCoK2m7969F9j99^4:c5969t59",
    "t29d4969t^103569d6p124tFy1l2EtCMgi10gH0I8>2u:3h49N71>^19e1>^yL9z59^:5x49d19d69F9t29t<9tvD9k?j1<v1A1s",
    ":Jb13M080d44h69lM7I6e18i24F5^512?2k1^28r11N2i24f37H7g16h:5n1969t8N|49h13n36d4M^49z19n497Cy79t:9t39t;",
    "9d396Cj2;b=B{29tD9t2La79d29d=9d3Di_1l3_d?9dg29t29d4916l@9d8FwpG9dl1C<Cj3Hs`1o1^h29d=9t?9u79jF8^49uHx",
    "11213j2j11>`N<au29",
);

fn next_vlq(bs: &[u8], i: &mut usize) -> u32 {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        let b = bs[*i];
        *i += 1;
        if b >= 0x5E {
            val |= ((b - 0x5E) as u32) << shift;
            shift += 5;
        } else {
            val |= ((b - 0x30) as u32) << shift;
            return val;
        }
    }
}

fn decode_ranges(encoded: &str) -> Vec<(u32, u32)> {
    let bs = encoded.as_bytes();
    let mut i = 0usize;
    let mut prev = 0u32;
    let mut out = Vec::new();
    while i < bs.len() {
        let gap = next_vlq(bs, &mut i);
        let span = next_vlq(bs, &mut i);
        let start = prev + gap;
        let end = start + span;
        out.push((start, end));
        prev = end + 1;
    }
    out
}

fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    let idx = ranges.partition_point(|&(s, _)| s <= cp);
    idx > 0 && cp <= ranges[idx - 1].1
}

pub fn is_unicode_letter(c: char) -> bool {
    static TABLE: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    in_ranges(TABLE.get_or_init(|| decode_ranges(LETTER_VLQ)), c as u32)
}

pub fn is_unicode_mark(c: char) -> bool {
    static TABLE: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    in_ranges(TABLE.get_or_init(|| decode_ranges(MARK_VLQ)), c as u32)
}

pub fn is_unicode_number(c: char) -> bool {
    static TABLE: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    in_ranges(TABLE.get_or_init(|| decode_ranges(NUMBER_VLQ)), c as u32)
}
